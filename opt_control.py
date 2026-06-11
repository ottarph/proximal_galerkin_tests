# Looking at the paper
#   Brenner et al. (2023) 
#   A Symmetric Interior Penalty Method for an 
#   Elliptic Distributed Optimal Control Problem 
#   with Pointwise State Constraints
# but using a C0 interior penalty method for the biharmonic equation, as in
#   Brenner et al. (2023)
#   C0 INTERIOR PENALTY METHODS FOR AN ELLIPTIC 
#   DISTRIBUTED OPTIMAL CONTROL PROBLEM WITH 
#   GENERAL TRACKING AND POINTWISE STATE CONSTRAINTS.


import numpy as np
import dolfinx as dfx
import dolfinx.fem.petsc as dfpetsc
import ufl
from mpi4py import MPI


from dg_optpar import get_dg_penalty_parameters_triangle

N = 40
p = 2

alpha_0 = 1.0e0
alpha_scaling = 1.0

LVPP_IT_TOL = 1e-6
LVPP_MAX_IT = 20
LVPP_IT_NORM = "H1"

petsc_prefix = "solver_"
petsc_options = {
    "snes_type": "newtonls",
    "snes_linesearch_type": "bt",
    "snes_stol": 1e-8,
    "snes_atol": 1e-8,
    "snes_rtol": 0.0,
    "snes_max_it": 200,

    "ksp_type": "preonly",
    "pc_type": "lu",
    "pc_factor_mat_solver_type": "mumps",

    "snes_monitor": None,
}


mesh = dfx.mesh.create_rectangle(MPI.COMM_WORLD, [[-4.0, -4.0], [4.0, 4.0]], [N, N],
                                 cell_type=dfx.mesh.CellType.triangle)
mesh.topology.create_connectivity(mesh.topology.dim, mesh.topology.dim - 1)
mesh.topology.create_connectivity(mesh.topology.dim - 1, mesh.topology.dim)

Yspace = dfx.fem.functionspace(mesh, ("CG", p))
Wspace = dfx.fem.functionspace(mesh, ("DG", 0))


y_D = dfx.fem.Function(Yspace, name="y_D")
y_D.x.array[:] = 0.0


bc_ents = dfx.mesh.exterior_facet_indices(mesh.topology)
bc_dofs = dfx.fem.locate_dofs_topological(Yspace, 1, bc_ents)
y_bc = dfx.fem.dirichletbc(y_D, bc_dofs)


sigma, sigma_bound = get_dg_penalty_parameters_triangle(mesh, 3.0, p)

normal = ufl.FacetNormal(mesh)

def SIP_biharm_energy(sigma, sigma_bound, u):

    energy  = 0.5 * ufl.inner(ufl.div(ufl.grad(u)), ufl.div(ufl.grad(u))) * ufl.dx

    energy -= ufl.avg(ufl.div(ufl.grad(u))) * ufl.jump(ufl.grad(u), normal) * ufl.dS

    energy += 0.5 * sigma / ufl.FacetArea(mesh)("+") * ufl.jump(ufl.grad(u), normal) * ufl.jump(ufl.grad(u), normal) * ufl.dS

    energy -= ufl.div(ufl.grad(u)) * ufl.dot(ufl.grad(u), normal) * ufl.ds

    energy += 0.5 * sigma_bound / ufl.FacetArea(mesh) * ufl.dot(ufl.grad(u), normal) * ufl.dot(ufl.grad(u), normal) * ufl.ds

    return energy


def obstacle_function(x):
    return x[0] * x[0] + x[1] * x[1] - 1.0

def y_bar_function_one(mod, x):
    return obstacle_function(x)

def y_bar_function_two(mod, x):
    assert mod in (np, ufl), "mod must be either np or ufl"
    
    r = mod.sqrt(x[0] * x[0] + x[1] * x[1])
    
    v = (r**2 - 1.0) * (1 - 0.5 * (r - 1.0))**4 + 0.25 * (r - 1.0)**2 * (r - 3.0)**4
    phi = ( 1.0 + 4.0 * ((r - 1.0) / 2) + 10.0 * ((r - 1.0) / 2)**2 + 20.0 * ((r - 1.0) / 2)**3 ) * (1 - 0.5 * (r - 1.0))**4
    w = 2.0 * mod.sin(np.pi / 8 * (x[0] + 4.0)) * mod.sin(np.pi / 8 * (x[1] + 4.0))
    return v + (1.0 - phi) * w

def y_bar_function_three(mod, x):
    assert mod in (np, ufl), "mod must be either np or ufl"
    
    w = 2.0 * mod.sin(np.pi / 8 * (x[0] + 4.0)) * mod.sin(np.pi / 8 * (x[1] + 4.0))
    return w

def y_bar_function(mod, x):
    assert mod in (np, ufl), "mod must be either np or ufl"
    
    r2 = x[0] * x[0] + x[1] * x[1]
    

    if mod is np:
        cond = np.where
    else:
        cond = ufl.conditional

    return cond(r2 < 1.0,     y_bar_function_one(mod, x),
               cond(r2 < 9.0, y_bar_function_two(mod, x), 
                              y_bar_function_three(mod, x)))

def u_bar_function(x):
    
    r2 = x[0] * x[0] + x[1] * x[1]
    
    val_one   = -ufl.div(ufl.grad(  y_bar_function_one(ufl, x)))
    val_two   = -ufl.div(ufl.grad(  y_bar_function_two(ufl, x)))
    val_three = -ufl.div(ufl.grad(y_bar_function_three(ufl, x)))

    return ufl.conditional(r2 <= 1.0,     val_one,
              ufl.conditional(r2 <= 9.0, val_two, 
                                     val_three))


def y_d_function(x):

    r2 = x[0] * x[0] + x[1] * x[1]

    val_one   = ufl.div(ufl.grad(ufl.div(ufl.grad(  y_bar_function_one(ufl, x))))) +   y_bar_function_one(ufl, x)
    val_two   = ufl.div(ufl.grad(ufl.div(ufl.grad(  y_bar_function_two(ufl, x))))) +   y_bar_function_two(ufl, x)
    val_three = ufl.div(ufl.grad(ufl.div(ufl.grad(y_bar_function_three(ufl, x))))) + y_bar_function_three(ufl, x)

    return ufl.conditional(r2 <= 1.0,     val_one + 2.0,
              ufl.conditional(r2 <= 9.0, val_two, 
                                     val_three))

y_bar = dfx.fem.Function(Yspace, name="y_bar")
y_bar_expr = dfx.fem.Expression(y_bar_function(ufl, ufl.SpatialCoordinate(mesh)), Yspace.element.interpolation_points)
y_bar.interpolate(y_bar_expr)
u_bar = dfx.fem.Function(Yspace, name="u_bar")
u_bar_expr = dfx.fem.Expression(u_bar_function(ufl.SpatialCoordinate(mesh)), Yspace.element.interpolation_points)
u_bar.interpolate(u_bar_expr)
y_d = dfx.fem.Function(Yspace, name="y_d")
y_d_expr = dfx.fem.Expression(y_d_function(ufl.SpatialCoordinate(mesh)), Yspace.element.interpolation_points)
y_d.interpolate(y_d_expr)
obstacle = dfx.fem.Function(Yspace, name="obstacle")
obstacle.interpolate(lambda x: obstacle_function(x))


writer = dfx.io.VTXWriter(mesh.comm, "output/opt_control_vars.bp", [y_bar, u_bar, y_d, obstacle])
writer.write(0.0)
writer.close()

beta = dfx.fem.Constant(mesh, 1.0)
alpha = dfx.fem.Constant(mesh, alpha_0)

y = dfx.fem.Function(Yspace, name="y")
y_old = dfx.fem.Function(Yspace, name="y_old")
lambda_ = dfx.fem.Function(Wspace, name="lambda")
psi_old = dfx.fem.Function(Wspace, name="psi_old")

MixedSpace = ufl.MixedFunctionSpace(Yspace, Wspace)
dy, dpsi = ufl.TestFunctions(MixedSpace)


biharm_energy = SIP_biharm_energy(sigma, sigma_bound, y)
biharm_bilin = ufl.derivative(biharm_energy, y, dy)


residual  = beta * biharm_bilin + ufl.inner(y - y_d, dy) * ufl.dx
residual -= alpha * ufl.inner(lambda_, dy) * ufl.dx
residual += y * dpsi * ufl.dx
residual -= (obstacle - ufl.exp(-psi_old + alpha * lambda_)) * dpsi * ufl.dx


problem = dfpetsc.NonlinearProblem(ufl.extract_blocks(residual), [y, lambda_], bcs=[y_bc],
                    petsc_options_prefix=petsc_prefix, petsc_options=petsc_options)



it_norm_form = dfx.fem.form(ufl.inner(
    ufl.grad(y - y_old), ufl.grad(y - y_old)) * ufl.dx
)

Uspace = dfx.fem.functionspace(mesh, ("DG", p-2))
u = dfx.fem.Function(Uspace, name="u")
u_expr = dfx.fem.Expression(-ufl.div(ufl.grad(y)), Uspace.element.interpolation_points)

y_rec = dfx.fem.Function(Yspace, name="y_rec")
trial_rec, test_rec = ufl.TrialFunction(Yspace), ufl.TestFunction(Yspace)
a_reconstruct = ufl.inner(ufl.grad(trial_rec), ufl.grad(test_rec)) * ufl.dx
L_reconstruct = ufl.inner(u, test_rec) * ufl.dx
problem_reconstruct = dfpetsc.LinearProblem(a_reconstruct, L_reconstruct, u=y_rec, bcs=[y_bc], 
                            petsc_options_prefix="reconstruct_", petsc_options={
    "ksp_type": "preonly",
    "pc_type": "lu",
    "pc_factor_mat_solver_type": "mumps",
})


writer_y = dfx.io.VTXWriter(mesh.comm, "output/opt_control_y.bp", [y])
writer_l = dfx.io.VTXWriter(mesh.comm, "output/opt_control_l.bp", [lambda_])
writer_u = dfx.io.VTXWriter(mesh.comm, "output/opt_control_u.bp", [u])
writer_y_rec = dfx.io.VTXWriter(mesh.comm, "output/opt_control_y_rec.bp", [y_rec])


total_it = 0
total_linsolves = 0
it_norm = np.inf
i = 0
while it_norm > LVPP_IT_TOL and i < LVPP_MAX_IT:

    y_old.x.array[:] = y.x.array
    psi_old.x.array[:] -= alpha.value * lambda_.x.array[:]
    y_old.x.scatter_forward()
    psi_old.x.scatter_forward()

    problem.solve()

    converged = problem.solver.getConvergedReason()
    num_iter = problem.solver.getIterationNumber()
    num_linsolves = problem.solver.getLinearSolveIterations()
    total_it += num_iter
    total_linsolves += num_linsolves

    if converged < 0:
        if mesh.comm.rank == 0:
            print(f"LVPP iteration {i} did not converge, reason: {converged}")
        break

    print(f"{converged = }, {num_iter = }, {num_linsolves = }")

    u.interpolate(u_expr)
    problem_reconstruct.solve()

    writer_y.write(i)
    writer_l.write(i)
    writer_u.write(i)
    writer_y_rec.write(i)

    it_norm = np.sqrt(mesh.comm.allreduce(dfx.fem.assemble_scalar(it_norm_form), op=MPI.SUM))

    if mesh.comm.rank == 0:
        print(f"LVPP iteration {i}, norm: {it_norm:.3e}")

    i += 1
    alpha.value *= alpha_scaling

writer_y.close()
writer_l.close()
writer_u.close()
writer_y_rec.close()

if mesh.comm.rank == 0:
    print(f"{i = }, {it_norm = :.2e}, {alpha.value = :.1e}, {total_it = }, {total_linsolves = }")
