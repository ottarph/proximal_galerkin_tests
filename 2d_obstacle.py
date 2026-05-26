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
def obstacle_function(x):
    return h - a * (x[0]**2 + x[1]**2)



N = 20
mesh = dfx.mesh.create_rectangle(comm, [[-1.0, -1.0], [1.0, 1.0]], [N, N], cell_type=dfx.mesh.CellType.triangle)
mesh.topology.create_connectivity(mesh.topology.dim - 1, mesh.topology.dim)


printroot(f"num global cells: {mesh.topology.index_map(mesh.topology.dim).size_global}")
printroot(f"num local cells: {comm.gather(mesh.topology.index_map(mesh.topology.dim).size_local, root=0)}")

dx = ufl.Measure("dx", domain=mesh)#, metadata={"quadrature_degree": 8})

p = 4

USE_BUBBLE = True
USE_CONT_LATENT = False
assert not (USE_BUBBLE and USE_CONT_LATENT), "Cannot use both bubble and continuous latent space!"

if USE_BUBBLE:
    enriched_element = basix.ufl.enriched_element(
        [basix.ufl.element("Lagrange", mesh.basix_cell(), p),
        basix.ufl.element("Bubble", mesh.basix_cell(), p + mesh.topology.dim)],
    )
    Uspace = dfx.fem.functionspace(mesh, enriched_element)
    Wspace = dfx.fem.functionspace(mesh, ("DG", p - 1))

elif USE_CONT_LATENT:
    Uspace = dfx.fem.functionspace(mesh, ("CG", p))
    Wspace = dfx.fem.functionspace(mesh, ("CG", p - 1))

else:
    Uspace = dfx.fem.functionspace(mesh, ("CG", p + 1))
    Wspace = dfx.fem.functionspace(mesh, ("DG", p - 1))


MixedSpace = ufl.MixedFunctionSpace(Uspace, Wspace)


uh_list = []
psih_list = []


uh = dfx.fem.Function(Uspace)
uh_last = dfx.fem.Function(Uspace)
du = ufl.TestFunction(Uspace)

psih = dfx.fem.Function(Wspace)
psih_last = dfx.fem.Function(Wspace)
dpsi = ufl.TestFunction(Wspace)

du, dpsi = ufl.TestFunctions(MixedSpace)

alpha_0 = 0.1
alpha = dfx.fem.Constant(mesh, alpha_0)
phi = obstacle_function(ufl.SpatialCoordinate(mesh))


F1 = alpha * ufl.inner(ufl.grad(uh), ufl.grad(du)) * ufl.dx \
     + psih * du * ufl.dx \
     - psih_last * du * ufl.dx

F2 = (uh - ufl.exp(psih) - phi) * dpsi * ufl.dx

F = F1 + F2



u_D = dfx.fem.Function(Uspace)
u_D.x.array[:] = 0.0
u_D.x.scatter_forward()
bc_ents = dfx.mesh.exterior_facet_indices(mesh.topology)
bc_dofs = dfx.fem.locate_dofs_topological(Uspace, mesh.topology.dim - 1, bc_ents)
bc = dfx.fem.dirichletbc(u_D, bc_dofs)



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
}

printroot("Nonlinear solver options:")
for k, v in petsc_options.items():
    printroot(f"  {k}: {v}")


problem = dfpetsc.NonlinearProblem(
    ufl.extract_blocks(F),
    [uh, psih],
    bcs=[bc],
    petsc_options=petsc_options,
    petsc_options_prefix="obstacle_",
)

stdout.flush()

u_vis_space = dfx.fem.functionspace(mesh, ("CG", p+mesh.topology.dim))
u_vis = dfx.fem.Function(u_vis_space)
policy = dfx.io.VTXMeshPolicy.reuse
policy = dfx.io.VTXMeshPolicy.update

OUTPUT_DIR = Path("output")
OUTPUT_DIR.mkdir(exist_ok=True)
out_path_u = OUTPUT_DIR / "obst_2d_u.bp"
out_path_psi = OUTPUT_DIR / "obst_2d_psi.bp"

writer_u = dfx.io.VTXWriter(comm, out_path_u, [u_vis], mesh_policy=policy)
writer_psi = dfx.io.VTXWriter(comm, out_path_psi, [psih], mesh_policy=policy)

increment_form = dfx.fem.form(ufl.inner(ufl.grad(uh - uh_last), ufl.grad(uh - uh_last)) * ufl.dx)
increment_norm = np.inf
iter = 0

increment_hist = []

num_linsolves = 0

while increment_norm > INCREMENT_TOL and iter < MAX_ITER:
    uh_last.x.array[:] = uh.x.array
    psih_last.x.array[:] = psih.x.array
    uh_last.x.scatter_forward()
    psih_last.x.scatter_forward()


    problem.solve()
    converged = problem.solver.getConvergedReason()
    num_iter = problem.solver.getIterationNumber()
    num_linsolves += problem.solver.getLinearSolveIterations()

    increment_norm = np.sqrt(comm.allreduce(dfx.fem.assemble_scalar(increment_form)))

    printroot(f"{iter}: Solve converged: {converged}, num iterations: {num_iter}, increment: {increment_norm:.2e}, alpha: {alpha.value:.2e}")

    iter += 1

    if num_iter < 5:
        alpha.value *= 2.0
        # alpha.value += 0.2
        pass
    elif num_iter > 10:
        alpha.value *= 0.5
    alpha.value = max(min(alpha.value, 1e10), alpha_0)

    increment_hist.append(increment_norm)
    u_vis.interpolate(uh)
    writer_u.write(iter-1)
    writer_psi.write(iter-1)

    # Check convergence
    if converged < 0:
        # https://petsc.org/release/manualpages/SNES/SNESConvergedReason/
        printroot("Nonlinear solve did not converge!")
        break

    if comm.rank == 0: stdout.flush()

writer_u.close()
writer_psi.close()

U_el = Uspace.element.basix_element
W_el = Wspace.element.basix_element
print(f"U element: {U_el.family.name}, degree: {U_el.degree}, discontinuous: {U_el.discontinuous}")
print(f"W element: {W_el.family.name}, degree: {W_el.degree}, discontinuous: {W_el.discontinuous}")
print(f"Number of linear solves: {num_linsolves}")


if comm.rank == 0:

    stdout.flush()

    plt.figure()
    plt.semilogy(np.arange(iter), np.array(increment_hist), 'k-')
    plt.title("Increment norm history")
    plt.xlabel("Iteration")
    plt.ylabel("Increment norm")

    plt.show()
