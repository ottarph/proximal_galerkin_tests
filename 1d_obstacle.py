import mpi4py.MPI as MPI
import numpy as np

import dolfinx as dfx
import ufl
import dolfinx.fem.petsc as dfpetsc

from sys import stdout
from mpi_tools import printr, printroot, printgathered

import matplotlib.pyplot as plt

from plot_1d import gather_plot_data_from_ranks

comm = MPI.COMM_WORLD


h = 0.5
a = 1.0
def obstacle_function(x):
    return h - a * x[0]**2



N = 20
mesh = dfx.mesh.create_interval(comm, N, [-1.0, 1.0])
mesh.topology.create_connectivity(mesh.topology.dim - 1, mesh.topology.dim)

printroot(f"num global cells: {mesh.topology.index_map(mesh.topology.dim).size_global}")
printroot(f"num local cells: {comm.gather(mesh.topology.index_map(mesh.topology.dim).size_local, root=0)}")

p = 4

# Uspace = "CG_p" + "Bubble(p+n)"
# Wspace = "DGp-1"
# Does not work, strange error in constructing bubble element.


Uspace = dfx.fem.functionspace(mesh, ("CG", p))
Wspace = dfx.fem.functionspace(mesh, ("DG", p - 1))

MixedSpace = ufl.MixedFunctionSpace(Uspace, Wspace)



uh = dfx.fem.Function(Uspace)
du = ufl.TestFunction(Uspace)

psih = dfx.fem.Function(Wspace)
psih_last = dfx.fem.Function(Wspace)
dpsi = ufl.TestFunction(Wspace)

du, dpsi = ufl.TestFunctions(MixedSpace)


alpha = dfx.fem.Constant(mesh, 10.0)
phi = obstacle_function(ufl.SpatialCoordinate(mesh))


F1 = alpha * ufl.inner(ufl.grad(uh), ufl.grad(du)) * ufl.dx \
     + psih * du * ufl.dx \
     + psih_last * du * ufl.dx

F2 = (uh - ufl.exp(psih) - phi) * dpsi * ufl.dx

F = F1 + F2



u_D = dfx.fem.Function(Uspace)
u_D.x.array[:] = 0.0
u_D.x.scatter_forward()
bc_ents = dfx.mesh.exterior_facet_indices(mesh.topology)
bc_dofs = dfx.fem.locate_dofs_topological(Uspace, mesh.topology.dim - 1, bc_ents)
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
    ufl.extract_blocks(F),
    [uh, psih],
    bcs=[bc],
    petsc_options=petsc_options,
    petsc_options_prefix="obstacle_",
)

stdout.flush()

problem.solve()
converged = problem.solver.getConvergedReason()
num_iter = problem.solver.getIterationNumber()


if comm.size == 1:
    plt.spy(problem.A[:,:])

printroot(f"Solve converged: {converged}, num iterations: {num_iter}")

xs_u, us = gather_plot_data_from_ranks(uh)
xs_psi, psis = gather_plot_data_from_ranks(psih)


if comm.rank == 0:
    plt.figure()
    
    for rank in range(comm.size):
        xu = xs_u[rank].flatten()
        u_vals = us[rank].flatten()
        plt.plot(xu, u_vals, 'k-')
        
        for element in range(len(psis[rank])):
            psi_vals = psis[rank][element].flatten()
            xpsi = xs_psi[rank][element].flatten()
            # plt.plot(xpsi, obstacle_function(xpsi[None,:]) + np.exp(psi_vals), 'r--')

            xx_el = np.linspace(xpsi[0], xpsi[-1], 10)
            plt.plot(xx_el, obstacle_function(xx_el[None,:]) + np.exp(np.interp(xx_el, xpsi, psi_vals)), 'r--')


    plt.plot([], [], 'k-', label="uh")
    plt.plot([], [], 'r--', label="uh^*")

    xx = np.linspace(-1.0, 1.0, 100)
    plt.plot(xx, obstacle_function(np.array([xx])), 'b:', label="obstacle")
    plt.legend()


if comm.rank == 0:
    plt.figure()
    for rank in range(comm.size):
        for element in range(len(psis[rank])):
            x = xs_psi[rank][element].flatten()
            psi_vals = psis[rank][element].flatten()
            plt.plot(x, psi_vals, 'k-')

plt.show()
