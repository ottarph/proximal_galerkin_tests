import mpi4py.MPI as MPI
import numpy as np

import dolfinx as dfx
import ufl
import dolfinx.fem.petsc as dfpetsc

from mpi_tools import printr, printroot, printgathered
from plot_1d import gather_plot_data_from_ranks
from sys import stdout

import matplotlib.pyplot as plt

comm = MPI.COMM_WORLD



N = 8
mesh = dfx.mesh.create_interval(comm, N, [-1.0, 1.0])
mesh.topology.create_connectivity(mesh.topology.dim - 1, mesh.topology.dim)

fspace = dfx.fem.functionspace(mesh, ("CG", 3))


printroot(f"num global cells: {mesh.topology.index_map(mesh.topology.dim).size_global}")
printroot(f"num local cells: {comm.gather(mesh.topology.index_map(mesh.topology.dim).size_local, root=0)}")

x = ufl.SpatialCoordinate(mesh)


def u_ex_call(x):
    # return 1.0 - x[0]**5
    return (1.0 - x[0]**2) * (1.0 + 0.5 * x[0]**2 + 0.25 * x[0]**4)

u_ex = u_ex_call(x)

uh = dfx.fem.Function(fspace)
du = ufl.TestFunction(fspace)

flux = dfx.fem.Constant(mesh, 1.0) + ufl.inner(uh, uh)


flux_ex = 1.0 + u_ex**2
source = -ufl.div(flux_ex * ufl.grad(u_ex))

F = ufl.inner(flux * ufl.grad(uh), ufl.grad(du)) * ufl.dx - source * du * ufl.dx


bc_ents = dfx.mesh.exterior_facet_indices(mesh.topology)
bc_dofs = dfx.fem.locate_dofs_topological(fspace, mesh.topology.dim - 1, bc_ents)
u_D = dfx.fem.Function(fspace)
u_D.interpolate(lambda x: eval(str(u_ex)))
u_D.x.scatter_forward()
bc = dfx.fem.dirichletbc(u_D, bc_dofs)


petsc_options = {
    "snes_type": "newtonls",
    "snes_linesearch_type": "none",
    "snes_stol": np.sqrt(np.finfo(np.float64).eps) * 1e-2,
    "snes_atol": 0,
    "snes_rtol": 0,
    "ksp_type": "preonly",
    "pc_type": "lu",
    "pc_factor_mat_solver_type": "mumps",
    "snes_monitor": None,
}

problem = dfpetsc.NonlinearProblem(
    F,
    uh,
    bcs=[bc],
    petsc_options=petsc_options,
    petsc_options_prefix="nonlinpoisson_",
)

stdout.flush()

num_linsolves = 0

problem.solve()
converged = problem.solver.getConvergedReason()
num_iter = problem.solver.getIterationNumber()
num_linsolves += problem.solver.getLinearSolveIterations()



printroot(f"Solve converged: {converged}, num iterations: {num_iter}")

print(f"Number of linear solves: {num_linsolves}")

f_el = fspace.element.basix_element
print(f"F space element: {f_el.family.name}, degree: {f_el.degree}, discontinuous: {f_el.discontinuous}")


error_sq = dfx.fem.assemble_scalar(dfx.fem.form(ufl.inner(uh - u_ex, uh - u_ex) * ufl.dx))
error_sq_tot = comm.allreduce(error_sq, op=MPI.SUM)
printroot(f"L2 error: {error_sq_tot**0.5}")

stdout.flush()

xs, us = gather_plot_data_from_ranks(uh)

if comm.rank == 0:
    plt.figure()

    for rank in range(comm.size):
        x = xs[rank].flatten()
        u_vals = us[rank].flatten()
        plt.plot(x, u_vals, label=f"Rank {rank}")

    x_fine = np.linspace(-1.0, 1.0, 200)
    plt.plot(x_fine, u_ex_call(x_fine.reshape(1,-1)).reshape(-1), 'k:', label="Exact solution")

    plt.legend()
    plt.show()

