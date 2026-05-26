import mpi4py.MPI as MPI
import numpy as np

import dolfinx as dfx
import ufl
import dolfinx.fem.petsc as dfpetsc

from sys import stdout
from mpi_tools import printr, printroot, printgathered

import matplotlib.pyplot as plt

comm = MPI.COMM_WORLD


h = 0.5
a = 1.0
def obstacle_function(x):
    return h - a * x[0]**2


def radius_residual(r):
    return a * r**2  + 2 * a * r * (1 - r) - h
def radius_grad(r):
    return 2 * a * (1 - r)

r = 0.0
if comm.rank == 0:
    from scipy import optimize
    r0 = 0.5
    r = optimize.newton(radius_residual, r0, fprime=radius_grad, tol=1e-12, maxiter=100)
r = comm.bcast(r, root=0)
assert 0.0 < r < 1.0, "Computed radius is out of bounds!"

def solution_np(x):
    xa = np.abs(x[0,:])
    phi_r = obstacle_function([r])
    u = np.where(xa < r,
                 obstacle_function(x),
                 phi_r / (1 - r) * (1 - xa))
    return u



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
Wspace = dfx.fem.functionspace(mesh, ("DG", p - 2))
# Wspace = dfx.fem.functionspace(mesh, ("CG", p - 2))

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


alpha = dfx.fem.Constant(mesh, 1.0)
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


uh_sol = dfx.fem.Function(Uspace)
uh_sol.x.array[:] = solution_np(Uspace.tabulate_dof_coordinates().T)
uh_sol.x.scatter_forward()
error_form = dfx.fem.form(ufl.inner(uh - uh_sol, uh - uh_sol) * ufl.dx)

INCREMENT_TOL = 1e-8
MAX_ITER = 50 * 2

petsc_options = {
    "snes_type": "newtonls",
    "snes_linesearch_type": "none",
    "snes_stol": 1e-8,
    "snes_atol": 1e-8,
    "snes_rtol": 1e-8,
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



increment_form = dfx.fem.form(ufl.inner(ufl.grad(uh - uh_last), ufl.grad(uh - uh_last)) * ufl.dx)
increment_norm = np.inf
iter = 0

increment_hist = []
error_hist = []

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
    error = np.sqrt(comm.allreduce(dfx.fem.assemble_scalar(error_form)))

    printroot(f"{iter}: Solve converged: {converged}, num iterations: {num_iter}, increment: {increment_norm:.2e}, alpha: {alpha.value:.2e}")

    iter += 1
    alpha.value *= 2.0
    # alpha.value += 0.2
    alpha.value = min(alpha.value, 1e10)

    increment_hist.append(increment_norm)
    error_hist.append(error)

    # Check convergence
    if converged < 0:
        printroot("Nonlinear solve did not converge!")
        printroot("Plotting last converged iterate...")
        dfpetsc.assign(uh_last, uh.x.petsc_vec)
        dfpetsc.assign(psih_last, psih.x.petsc_vec)
        break



U_el = Uspace.element.basix_element
W_el = Wspace.element.basix_element
print(f"U element: {U_el.family.name}, degree: {U_el.degree}, discontinuous: {U_el.discontinuous}")
print(f"W element: {W_el.family.name}, degree: {W_el.degree}, discontinuous: {W_el.discontinuous}")
print(f"Number of linear solves: {num_linsolves}")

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

        cells_ls_plot = r_ls_plot.reshape(-1, N_ls)
        cells_psih_plot = r_psih_plot.reshape(-1, N_ls)

        plt.plot(r_ls_plot, r_uh_plot, 'k-')

        for cell in range(cells_ls_plot.shape[0]):
            plt.plot(cells_ls_plot[cell,:], obstacle_function(cells_ls_plot[cell,:].reshape(1, -1)) + np.exp(cells_psih_plot[cell,:]), 'r--')

        plt.plot(r_ls_plot, obstacle_function(r_ls_plot.reshape(1, -1)), 'b:')


    plt.plot([], [], 'b:', label="obstacle")
    plt.plot([], [], 'k-', label=r"$u_h$")
    plt.plot([], [], 'r--', label=r"$u_h^*$")
    plt.legend()
    plt.title("Solution")


    plt.figure()

    for rank in range(comm.size):
        r_ls_plot = ls_plots[rank]
        r_uh_plot = uh_plots[rank]
        r_psih_plot = psih_plots[rank]

        cells_ls_plot = r_ls_plot.reshape(-1, N_ls)
        cells_psih_plot = r_psih_plot.reshape(-1, N_ls)

        plt.plot(r_ls_plot, r_uh_plot - solution_np(r_ls_plot.reshape(1, -1)), 'k-')

        for cell in range(cells_ls_plot.shape[0]):
            sol_cell = solution_np(cells_ls_plot[cell,:].reshape(1, -1))
            obst_cell = obstacle_function(cells_ls_plot[cell,:].reshape(1, -1))
            plt.plot(cells_ls_plot[cell,:], obst_cell + np.exp(cells_psih_plot[cell,:]) - sol_cell, 'r--')

        plt.axhline(0.0, color="black", alpha=0.5, lw=0.75)
        plt.plot([], [], 'k-', label=r"$u_h - u$")
        plt.plot([], [], 'r--', label=r"$u_h^* - u$")
        plt.legend()
        plt.title("Error in solution")


    plt.figure()


    for rank in range(comm.size):
        r_ls_plot = ls_plots[rank]
        r_uh_plot = uh_plots[rank]
        r_psih_plot = psih_plots[rank]


        plt.plot(r_ls_plot, np.fmin(0.0, r_uh_plot - obstacle_function(r_ls_plot.reshape(1, -1))), 'k-')

        cells_ls_plot = r_ls_plot.reshape(-1, N_ls)
        cells_psih_plot = r_psih_plot.reshape(-1, N_ls)
        for cell in range(cells_ls_plot.shape[0]):
            plt.plot(cells_ls_plot[cell,:], np.fmin(0.0, np.exp(cells_psih_plot[cell,:])), 'r--')

        plt.axhline(0.0, color='b', linestyle=':')


    plt.plot([], [], 'k-', label=r"$\mathrm{min}(0.0, u_h - \phi)$")
    plt.plot([], [], 'r--', label=r"$\mathrm{min}(0.0, u_h^* - \phi)$")
    plt.legend()
    plt.title("Violation of obstacle constraint")


    plt.figure()

    for rank in range(comm.size):
        r_ls_plot = ls_plots[rank]
        r_psih_plot = psih_plots[rank]

        cells_ls_plot = r_ls_plot.reshape(-1, N_ls)
        cells_psih_plot = r_psih_plot.reshape(-1, N_ls)

        for cell in range(cells_ls_plot.shape[0]):
            plt.plot(cells_ls_plot[cell,:], cells_psih_plot[cell,:], 'r--')

    plt.title(r"Latent variable $\psi_h$")


    plt.figure()
    plt.semilogy(np.arange(iter), np.array(increment_hist), 'k-')
    plt.title("Increment norm history")
    plt.xlabel("Iteration")
    plt.ylabel("Increment norm")

    plt.figure()
    plt.semilogy(np.arange(iter), np.array(error_hist), 'k-')
    plt.title("Error norm history")
    plt.xlabel("Iteration")
    plt.ylabel("Error norm")


    plt.show()
