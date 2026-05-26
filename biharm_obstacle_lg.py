import mpi4py.MPI as MPI
import numpy as np

import dolfinx as dfx
import ufl
import dolfinx.fem.petsc as dfpetsc
import basix.ufl

from sys import stdout
from mpi_tools import printr, printroot, printgathered

import matplotlib.pyplot as plt
from pathlib import Path

comm = MPI.COMM_WORLD


h = 0.5
a = 1.0
def obstacle_function(h, a, x):
    return h - a * (x[0]**2 + x[1]**2)



N = 40
p = 2
alpha_0 = 1.0e+0

cell_type = [
    dfx.mesh.CellType.triangle,
    dfx.mesh.CellType.quadrilateral,
][1]

INCREMENT_TOL = 1e-6
MAX_ITER = 50

petsc_options = {
    # https://petsc.org/release/manualpages/SNES/SNESSetFromOptions/
    "snes_type": "newtonls",
    "snes_linesearch_type": "bt",
    "snes_stol": 1e-8,
    "snes_atol": 1e-8,
    "snes_rtol": 1e-8,
    "snes_max_it": 40,
    "ksp_type": "preonly",
    "pc_type": "lu",
    "pc_factor_mat_solver_type": "mumps",
    # "snes_monitor": None,
    "ksp_error_if_not_converged": True,
    # "mat_mumps_icntl_14": 115,
}

mesh = dfx.mesh.create_rectangle(comm, [[-1.0, -1.0], [1.0, 1.0]], [N, N], cell_type=cell_type)
mesh.topology.create_connectivity(mesh.topology.dim - 1, mesh.topology.dim)


printroot(f"num global cells: {mesh.topology.index_map(mesh.topology.dim).size_global}")
printroot(f"num local cells: {comm.gather(mesh.topology.index_map(mesh.topology.dim).size_local, root=0)}")

dx = ufl.Measure("dx", domain=mesh)#, metadata={"quadrature_degree": 8})


Uspace = dfx.fem.functionspace(mesh, ("CG", p))
Vspace = dfx.fem.functionspace(mesh, ("CG", p))
Psispace = dfx.fem.functionspace(mesh, ("DG", 0))
# Psispace = dfx.fem.functionspace(mesh, ("CG", p - 1))
MixedSpace = ufl.MixedFunctionSpace(Uspace, Vspace, Psispace)

# Ensure polynomial degrees are sufficient for biharmonic discretization
U_el = Uspace.element.basix_element
V_el = Vspace.element.basix_element
assert U_el.degree >= 2, "Polynomial degree must be at least 2 for Uspace in biharmonic problem."
assert V_el.degree >= 2, "Polynomial degree must be at least 2 for Vspace in mixed biharmonic discretization."



uh = dfx.fem.Function(Uspace, name="u")
uh_last = dfx.fem.Function(Uspace)

vh = dfx.fem.Function(Vspace, name="v")
vh_last = dfx.fem.Function(Vspace)

lambda_h = dfx.fem.Function(Psispace, name="lambda")
psih_last = dfx.fem.Function(Psispace)

du, dv, dpsi = ufl.TestFunctions(MixedSpace)


alpha = dfx.fem.Constant(mesh, alpha_0)

from functools import partial
h_c = dfx.fem.Constant(mesh, h)
a_c = dfx.fem.Constant(mesh, a)
obstacle = partial(obstacle_function, h_c, a_c)
phi = obstacle(ufl.SpatialCoordinate(mesh))


F1 = ufl.inner(ufl.grad(vh), ufl.grad(du)) * ufl.dx \
     - lambda_h * du * ufl.dx

F1 += dfx.fem.Constant(mesh, 0.0) * uh * du * ufl.dx  # Dummy term to ensure proper assembly

F2 = ufl.inner(ufl.grad(uh), ufl.grad(dv)) * ufl.dx \
     - vh * dv * ufl.dx

F3 = (uh - ufl.exp(psih_last - alpha * lambda_h) - phi) * dpsi * ufl.dx

F = F1 + F2 + F3


u_D = dfx.fem.Function(Uspace)
u_D.x.array[:] = 0.0
u_D.x.scatter_forward()
bc_ents = dfx.mesh.exterior_facet_indices(mesh.topology)
bc_dofs = dfx.fem.locate_dofs_topological(Uspace, mesh.topology.dim - 1, bc_ents)
bc = dfx.fem.dirichletbc(u_D, bc_dofs)



problem = dfpetsc.NonlinearProblem(
    ufl.extract_blocks(F),
    [uh, vh, lambda_h],
    bcs=[bc],
    petsc_options=petsc_options,
    petsc_options_prefix="obstacle_",
)

stdout.flush()

u_vis_space = Uspace.clone()
u_vis = dfx.fem.Function(u_vis_space)
policy = dfx.io.VTXMeshPolicy.reuse
policy = dfx.io.VTXMeshPolicy.update

OUTPUT_DIR = Path("output")
OUTPUT_DIR.mkdir(exist_ok=True)
out_path_u = OUTPUT_DIR / "obst_bih_lg_u.bp"

writer_u = dfx.io.VTXWriter(comm, out_path_u, [u_vis], mesh_policy=policy)
writer_v = dfx.io.VTXWriter(comm, OUTPUT_DIR / "obst_bih_lg_v.bp", [vh], mesh_policy=policy)
writer_lambda = dfx.io.VTXWriter(comm, OUTPUT_DIR / "obst_bih_lg_lambda.bp", [lambda_h], mesh_policy=policy)

# increment_form = dfx.fem.form(ufl.inner(ufl.grad(uh - uh_last), ufl.grad(uh - uh_last)) * ufl.dx)
increment_form = dfx.fem.form(ufl.inner(ufl.grad(vh - vh_last), ufl.grad(vh - vh_last)) * ufl.dx)
increment_norm = np.inf
iter = 0

increment_hist = []

num_linsolves = 0

while increment_norm > INCREMENT_TOL and iter < MAX_ITER:
    uh_last.x.array[:] = uh.x.array
    vh_last.x.array[:] = vh.x.array
    psih_last.x.array[:] = psih_last.x.array[:] - alpha.value * lambda_h.x.array[:]
    uh_last.x.scatter_forward()
    vh_last.x.scatter_forward()
    psih_last.x.scatter_forward()


    problem.solve()
    converged = problem.solver.getConvergedReason()
    num_iter = problem.solver.getIterationNumber()
    num_linsolves += problem.solver.getLinearSolveIterations()

    increment_norm = np.sqrt(comm.allreduce(dfx.fem.assemble_scalar(increment_form)))

    printroot(f"{iter}: Solve converged: {converged}, num iterations: {num_iter}, increment: {increment_norm:.2e}, alpha: {alpha.value:.2e}")


    if num_iter < 5:
        alpha.value *= 2.0
        # alpha.value += 0.2 * alpha_0
        pass
    elif num_iter > 10:
        alpha.value *= 0.5
    alpha.value = max(min(alpha.value, 1e10), alpha_0)

    increment_hist.append(increment_norm)
    u_vis.interpolate(uh)
    writer_u.write(iter)
    writer_v.write(iter)
    writer_lambda.write(iter)
    iter += 1

    # Check convergence
    if converged < 0:
        # https://petsc.org/release/manualpages/SNES/SNESConvergedReason/
        printroot("Nonlinear solve did not converge!")
        break

    if comm.rank == 0: stdout.flush()


if increment_norm <= INCREMENT_TOL:
    printroot(f"LVPP solve converged in {iter} iterations ({increment_norm = :.2e}).")


printroot(f"{uh.x.array.shape = }, {vh.x.array.shape = }, {lambda_h.x.array.shape = }")

writer_u.close()
writer_v.close()
writer_lambda.close()

U_el = Uspace.element.basix_element
V_el = Vspace.element.basix_element
Psi_el = Psispace.element.basix_element
print(f"U element: {U_el.family.name}, degree: {U_el.degree}, discontinuous: {U_el.discontinuous}")
print(f"V element: {V_el.family.name}, degree: {V_el.degree}, discontinuous: {V_el.discontinuous}")
print(f"Psi element: {Psi_el.family.name}, degree: {Psi_el.degree}, discontinuous: {Psi_el.discontinuous}")
print(f"Number of linear solves: {num_linsolves}")

plt.figure()
plt.semilogy(np.arange(iter), np.array(increment_hist), 'k-')
plt.title("Increment norm history")
plt.xlabel("Iteration")
plt.ylabel("Increment norm")

plt.show()

