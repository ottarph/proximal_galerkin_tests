import mpi4py.MPI as MPI
import numpy as np

import dolfinx as dfx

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


num_local_cells = mesh.topology.index_map(mesh.topology.dim).size_local
if num_local_cells > 0:
    cell_geometric_ordering = np.argsort(fspace.tabulate_dof_coordinates()[fspace.dofmap.cell_dofs(0), 0])
else:
    cell_geometric_ordering = np.array([], dtype=np.int32)

local_cells_dofs = fspace.dofmap.list[:num_local_cells]
sorted_local_cells_dofs = local_cells_dofs[:,cell_geometric_ordering]

if DO_PRINT:
    printgathered(f"{local_cells_dofs = }")
    printgathered(f"{sorted_local_cells_dofs = }")

local_cells_x = fspace.tabulate_dof_coordinates()[local_cells_dofs,0]
sorted_local_cells_x = fspace.tabulate_dof_coordinates()[sorted_local_cells_dofs,0]

sorted_local_cells_u = u.x.array[sorted_local_cells_dofs]

if DO_PRINT:
    with np.printoptions(precision=3, suppress=True):
        printgathered(f"{local_cells_x = }")
        printgathered(f"{sorted_local_cells_x = }")

if comm.size == 1: breakpoint()


xs = comm.gather(sorted_local_cells_x, root=0)
us = comm.gather(sorted_local_cells_u, root=0)

if comm.rank == 0:
    for rank in range(comm.size):
        x = xs[rank].flatten()
        u_vals = us[rank].flatten()
        plt.plot(x, u_vals, '-', label=f"Rank {rank}")
    plt.legend()
    plt.show()



quit()


loc_size = fspace.dofmap.index_map.size_local
loc_x = fspace.tabulate_dof_coordinates()[:loc_size,0]

local_dofmap = fspace.dofmap.list[:mesh.topology.index_map(mesh.topology.dim).size_local]
global_dofmap = fspace.dofmap.index_map.local_to_global(local_dofmap.flatten()).reshape(local_dofmap.shape)

printgathered(f"{local_dofmap = }")
if comm.size == 1: breakpoint()
quit()

gathered_global_dofmap = comm.allgather(global_dofmap)
num_cells_per_rank = [ggd.shape[0] for ggd in gathered_global_dofmap]



loc_u = u.x.array[:loc_size]

# printgathered(f"{loc_x = }")
# printgathered(f"{loc_u = }")

xs = np.hstack(comm.allgather(loc_x))
us = np.hstack(comm.allgather(loc_u))

# print(f"{gathered_global_dofmap = }")
# print(f"{xs = }")

if comm.size == 1: breakpoint()

if comm.rank == 0:
    for rank in range(mesh.comm.size):
        dofs = gathered_global_dofmap[rank].flatten()
        x = xs[dofs]
        u = us[dofs]
        sort = np.argsort(x)
        x = x[sort]
        u = u[sort]
        plt.plot(x, u, label=f"Rank {rank}")
        plt.legend()
    plt.show()


quit()

conn_cv = mesh.topology.connectivity(mesh.topology.dim, 0)

printgathered(f"{im.size_local = }")
printgathered(f"{im.size_global = }")
printgathered(f"{im.ghosts = }")
printgathered(f"{conn_cv.array.shape = }")
printgathered(f"{im.global_to_local(im.ghosts) = }")


if comm.size == 1: breakpoint()
