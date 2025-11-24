import mpi4py.MPI as MPI

def printr(msg: str, comm=MPI.COMM_WORLD):
    rank = comm.Get_rank()
    print(f"[Rank {rank}] {msg}")

def printroot(msg: str, comm=MPI.COMM_WORLD):
    rank = comm.Get_rank()
    if rank == 0:
        print(f"[Rank {rank}] {msg}")

def printgathered(msg: str, comm=MPI.COMM_WORLD):
    rank = comm.Get_rank()
    all_msgs = comm.gather(f"[Rank {rank}] {msg}", root=0)
    if rank == 0:
        for m in all_msgs:
            print(m)


def main():

    import dolfinx as dfx
    from sys import stdout

    printr("foo")
    printroot("bar")

    comm = MPI.COMM_WORLD

    N = 10
    mesh = dfx.mesh.create_unit_square(comm, N, N, dfx.mesh.CellType.quadrilateral)

    im = mesh.topology.index_map(mesh.topology.dim)


    stdout.flush()
    comm.barrier()
        

    printr(f"num local cells: {im.size_local}")


    stdout.flush()
    comm.barrier()


    printroot(f"num global cells: {im.size_global}")

    comm.barrier()

    printgathered("baz")

    printgathered(f"num local cells: {im.size_local}")

    if comm.size == 1:
        breakpoint()
    else:
        printroot("Multiple ranks detected, skipping breakpoint.")


if __name__ == "__main__":
    main()
