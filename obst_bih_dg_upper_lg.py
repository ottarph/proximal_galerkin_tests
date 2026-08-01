"""Biharmonic upper-obstacle problem solved by proximal Galerkin.

The script minimizes the bending energy

    0.5 * integral_Omega (Delta u)^2 dx

subject to

    u = 0,  d_n u = -u_upper on the boundary,  and  u <= u_upper in Omega.

The displacement condition is imposed strongly.  The normal-derivative
condition is imposed weakly by the symmetric C0 interior-penalty method.
For the upper obstacle, the nonnegative slack is s = u_upper - u.  Applying the
dual-variable LVPP representation to s gives

    u = u_upper - exp(psi_old - alpha * lambda),

where lambda is the nonnegative upper-obstacle multiplier.

Use ``--domain l-shaped`` to remove the positive quadrant from the square, or
``--domain fsi`` to load ``data/fsi_tri_mesh.xdmf``.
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

from dg_optpar import get_dg_penalty_parameters_triangle
from mpi_tools import printroot


comm = MPI.COMM_WORLD


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upper", type=float, default=1.0, help="value of the upper boundary constraint")
    parser.add_argument("--neumann", type=float, default=1.0, help="negative value of neumann boundary condition")
    parser.add_argument(
        "--domain",
        choices=("square", "l-shaped", "fsi"),
        default="square",
        help="computational domain (default: square)",
    )
    parser.add_argument("--N", type=int, default=40, help="cells per coordinate direction")
    parser.add_argument("--degree", type=int, default=3, help="CG polynomial degree (at least 2)")
    parser.add_argument("--alpha", type=float, default=1.0e-1, help="initial LVPP step size")
    parser.add_argument("--max-iter", type=int, default=50, help="maximum LVPP iterations")
    parser.add_argument("--tol", type=float, default=1.0e-6, help="increment stopping tolerance")
    parser.add_argument("--no-plot", action="store_true", help="do not display convergence plots")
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

    # With even N, x=0 and y=0 are mesh lines. An entity is selected only
    # when the marker is true at all its vertices, so cells lying in the
    # closed positive quadrant (including those touching an axis) are omitted.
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
    if args.degree < 2:
        raise ValueError("Polynomial degree must be at least 2 for the biharmonic problem.")

    mesh = create_domain_mesh(args.domain, args.N)
    mesh.topology.create_connectivity(mesh.topology.dim - 1, mesh.topology.dim)

    printroot(f"domain: {args.domain}")
    printroot(f"num global cells: {mesh.topology.index_map(mesh.topology.dim).size_global}")
    printroot(
        "num local cells: "
        f"{comm.gather(mesh.topology.index_map(mesh.topology.dim).size_local, root=0)}"
    )

    dx = ufl.Measure("dx", domain=mesh)
    dS = ufl.Measure("dS", domain=mesh)
    ds = ufl.Measure("ds", domain=mesh)
    normal = ufl.FacetNormal(mesh)

    Uspace = dfx.fem.functionspace(mesh, ("CG", args.degree))
    Wspace = dfx.fem.functionspace(mesh, ("DG", 0))
    mixed_space = ufl.MixedFunctionSpace(Uspace, Wspace)

    sigma, sigma_bound = get_dg_penalty_parameters_triangle(mesh, 2.0, args.degree)

    uh = dfx.fem.Function(Uspace, name="u")
    uh_last = dfx.fem.Function(Uspace)
    lambda_h = dfx.fem.Function(Wspace, name="lambda")
    psi_last = dfx.fem.Function(Wspace)
    du, dpsi = ufl.TestFunctions(mixed_space)

    # u = 0 is imposed strongly on every exterior facet.
    u_D = dfx.fem.Function(Uspace)
    u_D.x.array[:] = 0.0
    u_D.x.scatter_forward()
    boundary_facets = dfx.mesh.exterior_facet_indices(mesh.topology)
    boundary_dofs = dfx.fem.locate_dofs_topological(
        Uspace, mesh.topology.dim - 1, boundary_facets
    )
    bc = dfx.fem.dirichletbc(u_D, boundary_dofs)

    # The second clamped boundary datum and the constant upper obstacle.
    normal_derivative = dfx.fem.Constant(mesh, -args.neumann)
    upper_obstacle = dfx.fem.Constant(mesh, args.upper)

    def normal_gradient(v):
        return ufl.dot(ufl.grad(v), normal)

    def a_h(u, v):
        """Symmetric C0 interior-penalty form, including boundary facets."""
        return (
            ufl.div(ufl.grad(u)) * ufl.div(ufl.grad(v)) * dx
            - ufl.avg(ufl.div(ufl.grad(u))) * ufl.jump(ufl.grad(v), normal) * dS
            - ufl.avg(ufl.div(ufl.grad(v))) * ufl.jump(ufl.grad(u), normal) * dS
            + sigma
            / ufl.FacetArea(mesh)("+")
            * ufl.jump(ufl.grad(u), normal)
            * ufl.jump(ufl.grad(v), normal)
            * dS
            - ufl.div(ufl.grad(u)) * normal_gradient(v) * ds
            - ufl.div(ufl.grad(v)) * normal_gradient(u) * ds
            + sigma_bound
            / ufl.FacetArea(mesh)
            * normal_gradient(u)
            * normal_gradient(v)
            * ds
        )

    alpha = dfx.fem.Constant(mesh, args.alpha)

    # For u <= 1 the multiplier enters with the opposite sign from the
    # lower-obstacle formulation in obst_bih_dg_lg.py.  The last two terms
    # are minus the Nitsche right-hand side for d_n u = normal_derivative.
    F_plate = (
        a_h(uh, du)
        + lambda_h * du * dx
        + ufl.div(ufl.grad(du)) * normal_derivative * ds
        - sigma_bound
        / ufl.FacetArea(mesh)
        * normal_derivative
        * normal_gradient(du)
        * ds
    )
    F_constraint = (
        uh + ufl.exp(psi_last - alpha * lambda_h) - upper_obstacle
    ) * dpsi * dx
    F = F_plate + F_constraint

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
        petsc_options_prefix="obstacle_bih_dg_upper_lg_",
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
        output_dir / f"obst_2d_bih_dg_upper_lg_u{domain_suffix}.bp",
        [u_vis],
        mesh_policy=dfx.io.VTXMeshPolicy.update,
    )
    writer_lambda = dfx.io.VTXWriter(
        comm,
        output_dir / f"obst_2d_bih_dg_upper_lg_constraint{domain_suffix}.bp",
        [u_bound_preserving, lambda_h],
        mesh_policy=dfx.io.VTXMeshPolicy.update,
    )

    increment_form = dfx.fem.form(a_h(uh - uh_last, uh - uh_last))
    displacement_fault_form = dfx.fem.form((uh - u_D) ** 2 * ds)
    normal_fault_form = dfx.fem.form(
        (normal_gradient(uh) - normal_derivative) ** 2 * ds
    )

    increment_norm = np.inf
    iteration = 0
    num_linsolves = 0
    increment_history = []
    displacement_fault_history = []
    normal_fault_history = []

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
        displacement_fault = np.sqrt(
            comm.allreduce(dfx.fem.assemble_scalar(displacement_fault_form), op=MPI.SUM)
        )
        normal_fault = np.sqrt(
            comm.allreduce(dfx.fem.assemble_scalar(normal_fault_form), op=MPI.SUM)
        )

        increment_history.append(increment_norm)
        displacement_fault_history.append(displacement_fault)
        normal_fault_history.append(normal_fault)

        printroot(
            f"{iteration}: SNES reason: {converged_reason}, "
            f"Newton iterations: {nonlinear_iterations}, "
            f"increment: {increment_norm:.2e}, alpha: {alpha.value:.2e}"
        )

        # The second approximation from proximal Galerkin is guaranteed to
        # satisfy the upper bound.  Keep the current alpha paired with the
        # multiplier that was computed using it, then promote psi to the
        # prior for the next proximal step.
        psi_current = psi_last.x.array - alpha.value * lambda_h.x.array
        u_bound_preserving.x.array[:] = upper_obstacle.value - np.exp(psi_current)
        u_bound_preserving.x.scatter_forward()

        u_vis.interpolate(uh)
        writer_u.write(iteration)
        writer_lambda.write(iteration)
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
    writer_lambda.close()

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
    if displacement_fault_history:
        printroot(
            "final boundary residuals: "
            f"||u||_L2(boundary)={displacement_fault_history[-1]:.3e}, "
            f"||d_n u + 1||_L2(boundary)={normal_fault_history[-1]:.3e}"
        )
    printroot(f"Number of linear solves: {num_linsolves}")

    if comm.rank == 0 and not args.no_plot:
        steps = np.arange(iteration)
        plt.figure()
        plt.semilogy(steps, increment_history, "k-")
        plt.title("Increment norm history")
        plt.xlabel("Iteration")
        plt.ylabel("Increment norm")

        plt.figure()
        plt.semilogy(
            steps,
            displacement_fault_history,
            "r-",
            label=r"$\|u\|_{L^2(\partial\Omega)}$",
        )
        plt.semilogy(
            steps,
            normal_fault_history,
            "b--",
            label=r"$\|\partial_n u+1\|_{L^2(\partial\Omega)}$",
        )
        plt.title("Boundary-condition residual history")
        plt.xlabel("Iteration")
        plt.ylabel("Boundary residual")
        plt.legend()
        plt.show()


if __name__ == "__main__":
    main()
