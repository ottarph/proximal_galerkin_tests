import mpi4py.MPI as MPI
import numpy as np

import dolfinx as dfx


def gather_plot_data_from_ranks(u: dfx.fem.Function) -> tuple[np.ndarray, np.ndarray]:

    assert u.function_space.dofmap.index_map_bs == 1, "Only implemented for scalar functions"

    fspace = u.function_space
    mesh = fspace.mesh
    comm = mesh.comm

    num_local_cells = mesh.topology.index_map(mesh.topology.dim).size_local
    if num_local_cells > 0:
        cell_geometric_ordering = np.argsort(fspace.tabulate_dof_coordinates()[fspace.dofmap.cell_dofs(0), 0])
    else:
        cell_geometric_ordering = np.array([], dtype=np.int32)

    local_cells_dofs = fspace.dofmap.list[:num_local_cells]
    sorted_local_cells_dofs = local_cells_dofs[:,cell_geometric_ordering]

    sorted_local_cells_x = fspace.tabulate_dof_coordinates()[sorted_local_cells_dofs,0]
    sorted_local_cells_u = u.x.array[sorted_local_cells_dofs]

    xs = comm.gather(sorted_local_cells_x, root=0)
    us = comm.gather(sorted_local_cells_u, root=0)

    if xs is None or us is None:
        xs = np.array([], dtype=np.float64)
        us = np.array([], dtype=np.float64)

    return xs, us


def main():

    from sys import stdout

    from mpi_tools import printr, printroot, printgathered

    import matplotlib.pyplot as plt

    comm = MPI.COMM_WORLD


    N = 8
    mesh = dfx.mesh.create_interval(comm, N, [-1.0, 1.0])

    im = mesh.topology.index_map(mesh.topology.dim)

    printroot(f"num global cells: {im.size_global}")
    printroot(f"num local cells: {comm.gather(im.size_local, root=0)}")


    DO_PRINT = False

    stdout.flush()
    comm.barrier()

    if DO_PRINT:
        with np.printoptions(precision=3, suppress=True):
            printgathered(f"{mesh.geometry.x[:,0] = }")

    h = 0.5
    a = 1.0
    def obstacle_function(x):
        return h - a * x[0]**2



    fspace = dfx.fem.functionspace(mesh, ("CG", 7))
    u = dfx.fem.Function(fspace)
    u.interpolate(obstacle_function)



    xs, us = gather_plot_data_from_ranks(u)

    if comm.rank == 0:
        for rank in range(comm.size):
            x = xs[rank].flatten()
            u_vals = us[rank].flatten()
            plt.plot(x, u_vals, '-', label=f"Rank {rank}")
        plt.legend()
        plt.show()


    return


if __name__ == "__main__":
    main()
