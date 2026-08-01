"""Poisson upper-obstacle problem solved by proximal Galerkin.

The script minimizes

    0.5 * integral_Omega |grad u|^2 dx - integral_Omega f*u dx

subject to

    u = 0 on the boundary and u <= u_upper in Omega.

Consequently, ``-Delta u = f`` away from the contact set.  The source ``f``
is spatially uniform and is controlled by ``--source`` (default: 1).  For the
upper obstacle, the nonnegative slack is ``s = u_upper - u`` and the LVPP
dual-variable representation is

    u = u_upper - exp(psi_old - alpha * lambda).

Use ``--domain l-shaped`` to remove the positive quadrant from the square, or
``--domain fsi`` to load ``data/fsi_mesh.xdmf``.
"""

import argparse
from pathlib import Path
from sys import stdout

import dolfinx as dfx
import dolfinx.fem.petsc as dfpetsc
import matplotlib.pyplot as plt
import mpi4py.MPI as MPI
import numpy as np
import ufl

from mpi_tools import printroot


comm = MPI.COMM_WORLD


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--upper",
        type=float,
        default=1.0,
        help="value of the upper obstacle (default: 1)",
    )
    parser.add_argument(
        "--source",
        type=float,
        default=1.0,
        help="uniform source f in -Delta u = f away from contact (default: 1)",
    )
    parser.add_argument(
        "--domain",
        choices=("square", "l-shaped", "fsi"),
        default="square",
        help="computational domain (default: square)",
    )
    parser.add_argument(
        "--N", type=int, default=40, help="cells per coordinate direction"
    )
    parser.add_argument(
        "--degree", type=int, default=2, help="CG polynomial degree (at least 1)"
    )
    parser.add_argument(
        "--alpha", type=float, default=1.0e-1, help="initial LVPP step size"
    )
    parser.add_argument(
        "--max-iter", type=int, default=50, help="maximum LVPP iterations"
    )
    parser.add_argument(
        "--tol", type=float, default=1.0e-6, help="increment stopping tolerance"
    )
    parser.add_argument(
        "--no-plot", action="store_true", help="do not display convergence plots"
    )
    return parser.parse_args()


def create_domain_mesh(domain, N):
    """Create a built-in domain or load the FSI benchmark mesh."""
    if domain == "fsi":
        data_dir = Path(__file__).resolve().parent / "data"
        mesh_candidates = (
            data_dir / "fsi_mesh.xdmf",
            data_dir / "fsi_tri_mesh.xdmf",
        )
        mesh_path = next(
            (
                path
                for path in mesh_candidates
                if path.is_file() and path.with_suffix(".h5").is_file()
            ),
            None,
        )
        if mesh_path is None:
            expected = ", ".join(str(path) for path in mesh_candidates)
            raise FileNotFoundError(
                "FSI mesh requires a same-stem XDMF/HDF5 pair; expected " + expected
            )
        with dfx.io.XDMFFile(comm, mesh_path, "r") as infile:
            return infile.read_mesh(name="mesh")

    if domain == "l-shaped" and N % 2:
        raise ValueError("--N must be even for the L-shaped domain.")

    square_mesh = dfx.mesh.create_rectangle(
        comm,
        [[-1.0, -1.0], [1.0, 1.0]],
        [N, N],
        cell_type=dfx.mesh.CellType.triangle,
    )
    if domain == "square":
        return square_mesh

    cells_to_keep = dfx.mesh.locate_entities(
        square_mesh,
        square_mesh.topology.dim,
        lambda x: np.logical_not(np.logical_and(x[0] > 0.0, x[1] > 0.0)),
    )
    l_shaped_mesh, _, _, _ = dfx.mesh.create_submesh(
        square_mesh, square_mesh.topology.dim, cells_to_keep
    )
    return l_shaped_mesh


def main():
    args = parse_args()
    if args.degree < 1:
        raise ValueError("Polynomial degree must be at least 1 for the Poisson problem.")
    if args.upper <= 0.0:
        raise ValueError("--upper must be positive so that u=0 is strictly feasible.")
    if args.alpha <= 0.0:
        raise ValueError("--alpha must be positive.")

    mesh = create_domain_mesh(args.domain, args.N)
    mesh.topology.create_connectivity(mesh.topology.dim - 1, mesh.topology.dim)

    printroot(f"domain: {args.domain}")
    printroot(f"source: {args.source:.6e}")
    printroot(f"num global cells: {mesh.topology.index_map(mesh.topology.dim).size_global}")
    printroot(
        "num local cells: "
        f"{comm.gather(mesh.topology.index_map(mesh.topology.dim).size_local, root=0)}"
    )

    dx = ufl.Measure("dx", domain=mesh)
    ds = ufl.Measure("ds", domain=mesh)

    Uspace = dfx.fem.functionspace(mesh, ("CG", args.degree))
    Wspace = dfx.fem.functionspace(mesh, ("DG", 0))
    mixed_space = ufl.MixedFunctionSpace(Uspace, Wspace)

    uh = dfx.fem.Function(Uspace, name="u")
    uh_last = dfx.fem.Function(Uspace)
    lambda_h = dfx.fem.Function(Wspace, name="lambda")
    psi_last = dfx.fem.Function(Wspace)
    psi_last.x.array[:] = np.log(args.upper)
    psi_last.x.scatter_forward()
    du, dpsi = ufl.TestFunctions(mixed_space)

    # Homogeneous Dirichlet data is the only boundary condition.
    u_D = dfx.fem.Function(Uspace)
    u_D.x.array[:] = 0.0
    u_D.x.scatter_forward()
    boundary_facets = dfx.mesh.exterior_facet_indices(mesh.topology)
    boundary_dofs = dfx.fem.locate_dofs_topological(
        Uspace, mesh.topology.dim - 1, boundary_facets
    )
    bc = dfx.fem.dirichletbc(u_D, boundary_dofs)

    source = dfx.fem.Constant(mesh, args.source)
    upper_obstacle = dfx.fem.Constant(mesh, args.upper)
    alpha = dfx.fem.Constant(mesh, args.alpha)

    # For u <= u_upper, the KKT equation is -Delta u - f + lambda = 0.
    F_poisson = (
        ufl.inner(ufl.grad(uh), ufl.grad(du))
        + lambda_h * du
        - source * du
    ) * dx
    F_constraint = (
        uh + ufl.exp(psi_last - alpha * lambda_h) - upper_obstacle
    ) * dpsi * dx
    F = F_poisson + F_constraint

    petsc_options = {
        "snes_type": "newtonls",
        "snes_linesearch_type": "bt",
        "snes_stol": 1.0e-8,
        "snes_atol": 1.0e-8,
        "snes_rtol": 1.0e-8,
        "snes_max_it": 40,
        "snes_error_if_not_converged": True,
        "ksp_type": "preonly",
        "pc_type": "lu",
        "pc_factor_mat_solver_type": "mumps",
        "ksp_error_if_not_converged": True,
    }

    problem = dfpetsc.NonlinearProblem(
        ufl.extract_blocks(F),
        [uh, lambda_h],
        bcs=[bc],
        petsc_options=petsc_options,
        petsc_options_prefix="obstacle_pois_upper_lg_",
    )
    stdout.flush()

    output_dir = Path("output")
    output_dir.mkdir(exist_ok=True)
    domain_suffix = {
        "square": "",
        "l-shaped": "_l_shaped",
        "fsi": "_fsi",
    }[args.domain]
    u_vis = dfx.fem.Function(Uspace.clone(), name="u")
    u_bound_preserving = dfx.fem.Function(Wspace, name="u_bound_preserving")
    writer_u = dfx.io.VTXWriter(
        comm,
        output_dir / f"obst_2d_pois_upper_lg_u{domain_suffix}.bp",
        [u_vis],
        mesh_policy=dfx.io.VTXMeshPolicy.update,
    )
    writer_constraint = dfx.io.VTXWriter(
        comm,
        output_dir / f"obst_2d_pois_upper_lg_constraint{domain_suffix}.bp",
        [u_bound_preserving, lambda_h],
        mesh_policy=dfx.io.VTXMeshPolicy.update,
    )

    increment_form = dfx.fem.form(
        ufl.inner(ufl.grad(uh - uh_last), ufl.grad(uh - uh_last)) * dx
    )
    boundary_fault_form = dfx.fem.form((uh - u_D) ** 2 * ds)

    increment_norm = np.inf
    iteration = 0
    num_linsolves = 0
    increment_history = []
    boundary_fault_history = []

    while increment_norm > args.tol and iteration < args.max_iter:
        uh_last.x.array[:] = uh.x.array
        uh_last.x.scatter_forward()

        problem.solve()
        converged_reason = problem.solver.getConvergedReason()
        nonlinear_iterations = problem.solver.getIterationNumber()
        num_linsolves += problem.solver.getLinearSolveIterations()

        increment_norm = np.sqrt(
            comm.allreduce(dfx.fem.assemble_scalar(increment_form), op=MPI.SUM)
        )
        boundary_fault = np.sqrt(
            comm.allreduce(dfx.fem.assemble_scalar(boundary_fault_form), op=MPI.SUM)
        )
        increment_history.append(increment_norm)
        boundary_fault_history.append(boundary_fault)

        printroot(
            f"{iteration}: SNES reason: {converged_reason}, "
            f"Newton iterations: {nonlinear_iterations}, "
            f"increment: {increment_norm:.2e}, alpha: {alpha.value:.2e}"
        )

        psi_current = psi_last.x.array - alpha.value * lambda_h.x.array
        u_bound_preserving.x.array[:] = upper_obstacle.value - np.exp(psi_current)
        u_bound_preserving.x.scatter_forward()

        u_vis.interpolate(uh)
        writer_u.write(iteration)
        writer_constraint.write(iteration)
        iteration += 1

        psi_last.x.array[:] = psi_current
        psi_last.x.scatter_forward()

        if nonlinear_iterations < 5:
            alpha.value *= 2.0
        elif nonlinear_iterations > 10:
            alpha.value *= 0.5
        alpha.value = max(min(alpha.value, 1.0e10), args.alpha)

        if converged_reason < 0:
            printroot("Nonlinear solve did not converge.")
            break
        if comm.rank == 0:
            stdout.flush()

    writer_u.close()
    writer_constraint.close()

    if increment_norm <= args.tol:
        printroot(
            f"LVPP solve converged in {iteration} iterations "
            f"(increment_norm={increment_norm:.2e})."
        )
    elif iteration == args.max_iter:
        printroot(f"LVPP solve reached the maximum of {args.max_iter} iterations.")

    lambda_min = comm.allreduce(float(lambda_h.x.array.min()), op=MPI.MIN)
    lambda_max = comm.allreduce(float(lambda_h.x.array.max()), op=MPI.MAX)
    u_min = comm.allreduce(float(uh.x.array.min()), op=MPI.MIN)
    u_max = comm.allreduce(float(uh.x.array.max()), op=MPI.MAX)
    u_bound_min = comm.allreduce(float(u_bound_preserving.x.array.min()), op=MPI.MIN)
    u_bound_max = comm.allreduce(float(u_bound_preserving.x.array.max()), op=MPI.MAX)
    printroot(f"u coefficient range: [{u_min:.6e}, {u_max:.6e}]")
    printroot(
        "bound-preserving reconstruction range: "
        f"[{u_bound_min:.6e}, {u_bound_max:.6e}]"
    )
    printroot(f"lambda range: [{lambda_min:.6e}, {lambda_max:.6e}]")
    if boundary_fault_history:
        printroot(
            "final boundary residual: "
            f"||u||_L2(boundary)={boundary_fault_history[-1]:.3e}"
        )
    printroot(f"Number of linear solves: {num_linsolves}")

    if comm.rank == 0 and not args.no_plot:
        steps = np.arange(iteration)
        plt.figure()
        plt.plot(steps, increment_history, "k-")
        plt.title("Increment norm history")
        plt.xlabel("Iteration")
        plt.ylabel("Increment norm")
        plt.yscale("log")

        plt.figure()
        plt.plot(steps, boundary_fault_history, "r-")
        plt.title("Boundary-condition residual history")
        plt.xlabel("Iteration")
        plt.ylabel(r"$\|u\|_{L^2(\partial\Omega)}$")
        plt.show()


if __name__ == "__main__":
    main()
