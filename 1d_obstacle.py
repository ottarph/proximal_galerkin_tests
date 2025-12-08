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



printroot(f"Solve converged: {converged}, num iterations: {num_iter}")



num_local_cells = mesh.topology.index_map(mesh.topology.dim).size_local
cell_bound_dofs = mesh.geometry.dofmap[:num_local_cells]
cell_bounds = mesh.geometry.x[cell_bound_dofs,0]

U_bound_dofs = Uspace.dofmap.list[:num_local_cells,[0,1]]
U_bounds = Uspace.tabulate_dof_coordinates()[U_bound_dofs,0]

allclose = comm.allgather(np.allclose(U_bounds, cell_bounds))
assert all(allclose), "Cell bounds do not match Uspace boundary dofs!"

assert np.diff(cell_bounds[:,0]).min() > 0.0, "Cells are not sorted ascending!"

N_ls = 20
cell_ls = np.linspace(cell_bounds[:,0], cell_bounds[:,1], N_ls).T

cell_ls_eval = np.zeros((num_local_cells, N_ls, 3), dtype=np.float64)
cell_ls_eval[:,:,0] = cell_ls
cell_ls_eval = cell_ls_eval.reshape((-1, 3))
cell_nums_eval = np.repeat(np.arange(num_local_cells), N_ls)

uh_evals = uh.eval(cell_ls_eval, cell_nums_eval)
psih_evals = psih.eval(cell_ls_eval, cell_nums_eval)

rank_ls_plot = cell_ls_eval[:,0]
rank_uh_plot = uh_evals.reshape(-1)
rank_psih_plot = psih_evals.reshape(-1)

ls_plots = comm.gather(rank_ls_plot, root=0)
uh_plots = comm.gather(rank_uh_plot, root=0)
psih_plots = comm.gather(rank_psih_plot, root=0)

if comm.rank == 0:


    plt.figure()


    for rank in range(comm.size):
        r_ls_plot = ls_plots[rank]
        r_uh_plot = uh_plots[rank]
        r_psih_plot = psih_plots[rank]


        plt.plot(r_ls_plot, r_uh_plot, 'k-')
        plt.plot(r_ls_plot, obstacle_function(r_ls_plot.reshape(1, -1)) + np.exp(r_psih_plot), 'r--')
        plt.plot(r_ls_plot, obstacle_function(r_ls_plot.reshape(1, -1)), 'b:')


    plt.plot([], [], 'b:', label="obstacle")
    plt.plot([], [], 'k-', label="$u_h$")
    plt.plot([], [], 'r--', label="$u_h^*$")
    plt.legend()


    
    plt.figure()


    for rank in range(comm.size):
        r_ls_plot = ls_plots[rank]
        r_uh_plot = uh_plots[rank]
        r_psih_plot = psih_plots[rank]


        plt.plot(r_ls_plot, r_uh_plot - obstacle_function(r_ls_plot.reshape(1, -1)), 'k-')
        plt.plot(r_ls_plot, np.exp(r_psih_plot), 'r--')
        plt.axhline(0.0, color='b', linestyle=':')


    plt.plot([], [], 'k-', label=r"$u_h - \phi$")
    plt.plot([], [], 'r--', label=r"$u_h^* - \phi$")
    plt.legend()


    plt.figure()


    for rank in range(comm.size):
        r_ls_plot = ls_plots[rank]
        r_uh_plot = uh_plots[rank]
        r_psih_plot = psih_plots[rank]


        plt.plot(r_ls_plot, np.fmin(0.0, r_uh_plot - obstacle_function(r_ls_plot.reshape(1, -1))), 'k-')
        plt.plot(r_ls_plot, np.fmin(0.0, np.exp(r_psih_plot)), 'r--')
        plt.axhline(0.0, color='b', linestyle=':')


    plt.plot([], [], 'k-', label=r"$\mathrm{min}(0.0, u_h - \phi)$")
    plt.plot([], [], 'r--', label=r"$\mathrm{min}(0.0, u_h^* - \phi)$")
    plt.legend()





plt.show()
