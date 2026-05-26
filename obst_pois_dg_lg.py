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

alpha_0 = 1.0

N = 20
mesh = dfx.mesh.create_rectangle(comm, [[-1.0, -1.0], [1.0, 1.0]], [N, N], 
                                 cell_type=dfx.mesh.CellType.triangle, 
                                 diagonal=dfx.mesh.DiagonalType.crossed,
                                 )
mesh.topology.create_connectivity(mesh.topology.dim - 1, mesh.topology.dim)


printroot(f"num global cells: {mesh.topology.index_map(mesh.topology.dim).size_global}")
printroot(f"num local cells: {comm.gather(mesh.topology.index_map(mesh.topology.dim).size_local, root=0)}")

dx = ufl.Measure("dx", domain=mesh)
dS = ufl.Measure("dS", domain=mesh)
ds = ufl.Measure("ds", domain=mesh)

normal = ufl.FacetNormal(mesh)

p = 3
Uspace = dfx.fem.functionspace(mesh, ("DG", p))
Wspace = dfx.fem.functionspace(mesh, ("DG", 0))

MixedSpace = ufl.MixedFunctionSpace(Uspace, Wspace)




uh = dfx.fem.Function(Uspace, name="u")
uh_last = dfx.fem.Function(Uspace)
k = 0.75
uh_last.interpolate(lambda x: 0.0*x[0] + k * (1.0 + x[0]) * (1.0 - x[0]) * (1.0 + x[1]) * (1.0 - x[1]))
print(f"{uh_last.x.array.min() = }, {uh_last.x.array.max() = }")
uh_last.x.scatter_forward()
du = ufl.TestFunction(Uspace)

lambda_h = dfx.fem.Function(Wspace, name="lambda")
psih_last = dfx.fem.Function(Wspace)
psih_last.interpolate(dfx.fem.Expression(ufl.ln(uh_last - obstacle_function(ufl.SpatialCoordinate(mesh))), Wspace.element.interpolation_points))
dpsi = ufl.TestFunction(Wspace)

du, dpsi = ufl.TestFunctions(MixedSpace)


u_D = dfx.fem.Function(Uspace)
u_D.x.array[:] = 0.0
u_D.x.scatter_forward()



def a_h(sigma, u, v):
    return ufl.inner(ufl.grad(u), ufl.grad(v)) * dx + \
        -ufl.jump(ufl.inner(ufl.grad(u), normal)) * ufl.jump(v) * dS + \
        -ufl.jump(ufl.inner(ufl.grad(v), normal)) * ufl.jump(u) * dS + \
        sigma / ufl.FacetArea(mesh)("+") * ufl.jump(u) * ufl.jump(v) * dS + \
        -ufl.dot(ufl.grad(u), normal) * v * ds + \
        -ufl.dot(ufl.grad(v), normal) * u * ds + \
        + sigma / ufl.FacetArea(mesh) * u * v * ds
        


alpha = dfx.fem.Constant(mesh, alpha_0)
phi = obstacle_function(ufl.SpatialCoordinate(mesh))

sigma = dfx.fem.Constant(mesh, 2.0 * 3.0 * p * (p + 1))
sigma_bound = dfx.fem.Constant(mesh, sigma.value)

F1 = a_h(sigma, uh, du) + \
    -lambda_h * du * ufl.dx + \
    -ufl.dot(ufl.grad(du), normal) * u_D * ds + \
    sigma_bound / ufl.FacetArea(mesh) * u_D * du * ds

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
    "snes_monitor": None,
    # "snes_error_if_not_converged": True,
    # "ksp_error_if_not_converged": True,
}


problem = dfpetsc.NonlinearProblem(
    ufl.extract_blocks(F),
    [uh, lambda_h],
    bcs=None,
    petsc_options=petsc_options,
    petsc_options_prefix="obstacle_dg_",
)



stdout.flush()

u_vis_space = Uspace.clone()
u_vis = dfx.fem.Function(u_vis_space, name="u")
policy = dfx.io.VTXMeshPolicy.reuse
policy = dfx.io.VTXMeshPolicy.update

OUTPUT_DIR = Path("output")
OUTPUT_DIR.mkdir(exist_ok=True)
out_path_u = OUTPUT_DIR / "obst_2d_dg_lg_u.bp"
out_path_lambda = OUTPUT_DIR / "obst_2d_dg_lg_lambda.bp"

writer_u = dfx.io.VTXWriter(comm, out_path_u, [u_vis], mesh_policy=policy)
writer_lambda = dfx.io.VTXWriter(comm, out_path_lambda, [lambda_h], mesh_policy=policy)

increment_form = dfx.fem.form(ufl.inner(ufl.grad(uh - uh_last), ufl.grad(uh - uh_last)) * ufl.dx)
increment_form = dfx.fem.form(a_h(sigma, uh - uh_last, uh - uh_last))
increment_norm = np.inf
iter = 0


increment_hist = []

num_linsolves = 0

bc_fault_form = dfx.fem.form((uh - u_D) * (uh - u_D) * ds)
bc_fault_hist = []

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
    plt.semilogy(np.arange(iter), np.array(bc_fault_hist), 'r-')
    plt.title("Boundary condition fault history")
    plt.xlabel("Iteration")
    plt.ylabel("Boundary condition fault")

    plt.show()
