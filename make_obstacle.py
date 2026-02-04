import dolfinx as dfx
import mpi4py.MPI as MPI
from functools import partial

comm = MPI.COMM_WORLD

h = 0.5
a = 1.0
def obstacle_function(h, a, x):
    return h - a * (x[0]**2 + x[1]**2)

N = 40
cell_type = [
    dfx.mesh.CellType.triangle,
    dfx.mesh.CellType.quadrilateral,
][0]
mesh = dfx.mesh.create_rectangle(comm, [[-1.0, -1.0], [1.0, 1.0]], [N, N], cell_type=cell_type)


U = dfx.fem.functionspace(mesh, ("CG", 2))
u = dfx.fem.Function(U)
obstacle = partial(obstacle_function, h, a)
u.interpolate(obstacle)

writer = dfx.io.VTXWriter(comm, "output/obstacle.bp", [u])
writer.write(0.0)
writer.close()
