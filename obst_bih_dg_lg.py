import mpi4py.MPI as MPI
import numpy as np

import dolfinx as dfx
import ufl
import dolfinx.fem.petsc as dfpetsc
import basix.ufl

from sys import stdout
from mpi_tools import printr, printroot, printgathered

from dg_optpar import get_dg_penalty_parameters_triangle

import matplotlib.pyplot as plt
from pathlib import Path

comm = MPI.COMM_WORLD


h = 0.5
a = 1.0
def obstacle_function(x):
    return h - a * (x[0]**2 + x[1]**2)

alpha_0 = 1.0e-1

N = 40
mesh = dfx.mesh.create_rectangle(comm, [[-1.0, -1.0], [1.0, 1.0]], [N, N], 
                                 cell_type=dfx.mesh.CellType.triangle,
                                #  diagonal=dfx.mesh.DiagonalType.crossed,
                                 )
mesh.topology.create_connectivity(mesh.topology.dim - 1, mesh.topology.dim)


printroot(f"num global cells: {mesh.topology.index_map(mesh.topology.dim).size_global}")
printroot(f"num local cells: {comm.gather(mesh.topology.index_map(mesh.topology.dim).size_local, root=0)}")

dx = ufl.Measure("dx", domain=mesh)
dS = ufl.Measure("dS", domain=mesh)
ds = ufl.Measure("ds", domain=mesh)
normal = ufl.FacetNormal(mesh)

p = 3
assert p >= 2, "Polynomial degree must be at least 2 for biharmonic problem with DG formulation."
Uspace = dfx.fem.functionspace(mesh, ("CG", p))
Wspace = dfx.fem.functionspace(mesh, ("DG", 0))

MixedSpace = ufl.MixedFunctionSpace(Uspace, Wspace)

from dg_optpar import get_dg_penalty_parameters_triangle
sigma, sigma_bound = get_dg_penalty_parameters_triangle(mesh, 2.0, p)


uh = dfx.fem.Function(Uspace, name="u")
uh_last = dfx.fem.Function(Uspace)
du = ufl.TestFunction(Uspace)

lambda_h = dfx.fem.Function(Wspace, name="lambda")
psih_last = dfx.fem.Function(Wspace)
dpsi = ufl.TestFunction(Wspace)

du, dpsi = ufl.TestFunctions(MixedSpace)


u_D = dfx.fem.Function(Uspace)
u_D.x.array[:] = 0.0
u_D.x.scatter_forward()

g_D = dfx.fem.Function(Uspace)
g_D.x.array[:] = 0.0
g_D.x.scatter_forward()


bc_ents = dfx.mesh.exterior_facet_indices(mesh.topology)
bc_dofs = dfx.fem.locate_dofs_topological(Uspace, mesh.topology.dim - 1, bc_ents)
bc = dfx.fem.dirichletbc(u_D, bc_dofs)



def a_h(sigma, u, v):
    # Assumes strong boundary conditions for displacement
    return ufl.div(ufl.grad(u)) * ufl.div(ufl.grad(v)) * dx + \
        -ufl.avg(ufl.div(ufl.grad(u))) * ufl.jump(ufl.grad(v), normal) * dS + \
        -ufl.avg(ufl.div(ufl.grad(v))) * ufl.jump(ufl.grad(u), normal) * dS + \
        sigma / ufl.FacetArea(mesh)("+") * ufl.jump(ufl.grad(u), normal) * ufl.jump(ufl.grad(v), normal) * dS + \
        -ufl.div(ufl.grad(u)) * ufl.dot(ufl.grad(v), normal) * ds + \
        -ufl.div(ufl.grad(v)) * ufl.dot(ufl.grad(u), normal) * ds + \
        + sigma_bound / ufl.FacetArea(mesh) * ufl.dot(ufl.grad(u), normal) * ufl.dot(ufl.grad(v), normal) * ds
        



alpha = dfx.fem.Constant(mesh, alpha_0)
phi = obstacle_function(ufl.SpatialCoordinate(mesh))


F1 = a_h(sigma, uh, du) + \
    -lambda_h * du * ufl.dx + \
    -ufl.div(ufl.grad(du)) * g_D * ds + \
    sigma_bound / ufl.FacetArea(mesh) * g_D * ufl.dot(ufl.grad(du), normal) * ds

F2 = (uh - ufl.exp(psih_last - alpha * lambda_h) - phi) * dpsi * dx

F = F1 + F2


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
    # "snes_error_if_not_converged": True,
    # "ksp_error_if_not_converged": True,
}


problem = dfpetsc.NonlinearProblem(
    ufl.extract_blocks(F),
    [uh, lambda_h],
    bcs=[bc],
    petsc_options=petsc_options,
    petsc_options_prefix="obstacle_bih_dg_",
)

stdout.flush()

u_vis_space = Uspace.clone()
u_vis = dfx.fem.Function(u_vis_space, name="u")
policy = dfx.io.VTXMeshPolicy.reuse
policy = dfx.io.VTXMeshPolicy.update

OUTPUT_DIR = Path("output")
OUTPUT_DIR.mkdir(exist_ok=True)
out_path_u = OUTPUT_DIR / "obst_2d_bih_dg_lg_u.bp"
out_path_lambda = OUTPUT_DIR / "obst_2d_bih_dg_lg_lambda.bp"

writer_u = dfx.io.VTXWriter(comm, out_path_u, [u_vis], mesh_policy=policy)
writer_lambda = dfx.io.VTXWriter(comm, out_path_lambda, [lambda_h], mesh_policy=policy)

# increment_form = dfx.fem.form(ufl.inner(ufl.grad(uh - uh_last), ufl.grad(uh - uh_last)) * ufl.dx)
increment_form = dfx.fem.form(a_h(sigma, uh - uh_last, uh - uh_last))
increment_norm = np.inf
iter = 0

increment_hist = []

bc_fault_form = dfx.fem.form((uh - u_D) * (uh - u_D) * ds)
bc_fault_hist = []

clamp_bc_fault_form = dfx.fem.form(ufl.dot(ufl.grad(uh - u_D), normal) * ufl.dot(ufl.grad(uh - u_D), normal) * ds)
clamp_bc_fault_hist = []

num_linsolves = 0
while increment_norm > INCREMENT_TOL and iter < MAX_ITER:
    uh_last.x.array[:] = uh.x.array
    psih_last.x.array[:] = psih_last.x.array[:] - alpha.value * lambda_h.x.array[:]
    uh_last.x.scatter_forward()
    psih_last.x.scatter_forward()


    problem.solve()
    converged = problem.solver.getConvergedReason()
    num_iter = problem.solver.getIterationNumber()
    num_linsolves += problem.solver.getLinearSolveIterations()

    increment_norm = np.sqrt(comm.allreduce(dfx.fem.assemble_scalar(increment_form)))

    bc_fault = np.sqrt(comm.allreduce(dfx.fem.assemble_scalar(bc_fault_form)))
    bc_fault_hist.append(bc_fault)

    clamp_bc_fault = np.sqrt(comm.allreduce(dfx.fem.assemble_scalar(clamp_bc_fault_form)))
    clamp_bc_fault_hist.append(clamp_bc_fault)

    printroot(f"{iter}: Solve converged: {converged}, num iterations: {num_iter}, increment: {increment_norm:.2e}, alpha: {alpha.value:.2e}")

    iter += 1

    if num_iter < 5:
        alpha.value *= 2.0
        # alpha.value += 0.2
        # pass
    elif num_iter > 10:
        alpha.value *= 0.5
    alpha.value = max(min(alpha.value, 1e10), alpha_0)

    increment_hist.append(increment_norm)
    u_vis.interpolate(uh)
    writer_u.write(iter-1)
    writer_lambda.write(iter-1)

    # Check convergence
    if converged < 0:
        # https://petsc.org/release/manualpages/SNES/SNESConvergedReason/
        printroot("Nonlinear solve did not converge!")
        break

    if comm.rank == 0: stdout.flush()

writer_u.close()
writer_lambda.close()

print(f"{uh.x.array.shape = }, {lambda_h.x.array.shape = }")
print(f"{lambda_h.x.array.min() = :.2e}, {lambda_h.x.array.max() = :.2e}")
print(f"{np.any(np.isnan(lambda_h.x.array)) = }, {np.any(np.isinf(lambda_h.x.array)) = }")
print(f"{np.exp(-alpha.value * lambda_h.x.array).min() = :.2e}, {np.exp(-alpha.value * lambda_h.x.array).max() = :.2e}")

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

    plt.figure()
    plt.semilogy(np.arange(iter), np.array(bc_fault_hist), 'r-', label="Dirichlet BC fault")
    plt.title("Boundary condition fault history")
    plt.xlabel("Iteration")
    plt.ylabel("Boundary condition fault")
    plt.semilogy(np.arange(iter), np.array(clamp_bc_fault_hist), 'b--', label="Clamped BC fault")

    plt.legend()
    plt.show()
