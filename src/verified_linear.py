"""Linear tetrahedral elasticity shared by reference FEM and XPBD.

Engineering strains [xx, yy, zz, 2xy, 2yz, 2xz]. Each row of A is
a linear XPBD constraint; 0.5 * ||A u||² = element elastic energy.
Compliance is ONE because E and volume are already included in A.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from numba import njit
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import spsolve


@dataclass
class LinearSystem:
    rest: np.ndarray
    tets: np.ndarray
    dofs: np.ndarray
    rows: np.ndarray
    volumes: np.ndarray
    inverse_mass: np.ndarray

    @property
    def free(self):
        return self.inverse_mass > 0


def prepare(rest, tets, young_pa, poisson, density, fixed_dofs):
    rest = np.asarray(rest, dtype=float)
    raw_tets = np.asarray(tets)
    fixed_dofs = np.asarray(fixed_dofs)
    if rest.ndim != 2 or rest.shape[1] != 3 or not np.isfinite(rest).all():
        raise ValueError('Rest coordinates must be finite N by 3')
    if raw_tets.ndim != 2 or raw_tets.shape[1] != 4 or raw_tets.size == 0 or not np.issubdtype(raw_tets.dtype, np.integer):
        raise ValueError('Tetrahedra require nonempty integer N by 4 connectivity')
    if np.any(raw_tets < 0) or np.any(raw_tets >= len(rest)):
        raise ValueError('Tetrahedron index out of bounds')
    if fixed_dofs.dtype != np.bool_ or fixed_dofs.shape != rest.shape:
        raise ValueError('Fixed DOFs must be an N by 3 boolean mask')
    if not np.isfinite([young_pa, poisson, density]).all() or young_pa <= 0 or density <= 0 or not -1 < poisson < .5:
        raise ValueError('Invalid elastic material or density')
    tets = np.asarray(tets, dtype=np.int64)
    dm = np.stack([rest[tets[:, i]] - rest[tets[:, 0]] for i in (1, 2, 3)], axis=2)
    volume = np.abs(np.linalg.det(dm)) / 6
    if np.any(volume <= 1e-18):
        raise ValueError('Degenerate element')
    inv = np.linalg.inv(dm)
    grad = np.concatenate((-inv.sum(axis=1)[:, None, :], inv), axis=1)
    b = np.zeros((len(tets), 6, 12))
    for node in range(4):
        gx, gy, gz = grad[:, node, :].T
        j = 3 * node
        b[:, 0, j] = gx
        b[:, 1, j+1] = gy
        b[:, 2, j+2] = gz
        b[:, 3, j], b[:, 3, j+1] = gy, gx
        b[:, 4, j+1], b[:, 4, j+2] = gz, gy
        b[:, 5, j], b[:, 5, j+2] = gz, gx
    mu = young_pa / (2*(1+poisson))
    lam = young_pa*poisson / ((1+poisson)*(1-2*poisson))
    d = np.diag([2*mu]*3 + [mu]*3)
    d[:3, :3] += lam
    rows = np.sqrt(volume)[:, None, None] * np.einsum('ij,njk->nik', np.linalg.cholesky(d).T, b)
    mass = np.zeros(len(rest))
    for i in range(4):
        np.add.at(mass, tets[:, i], density*volume/4)
    if np.any(mass <= 0):
        raise ValueError('Unconnected nodes have no physical mass')
    inverse = np.repeat(1/np.maximum(mass, 1e-30), 3)
    inverse[np.asarray(fixed_dofs).reshape(-1)] = 0
    dofs = (3*tets[:, :, None]+np.arange(3)).reshape(-1, 12)
    return LinearSystem(rest, tets, dofs, np.ascontiguousarray(rows), volume, inverse)


@njit(cache=True)
def internal_force(u, dofs, rows):
    out = np.zeros(len(u))
    for e in range(len(dofs)):
        for c in range(rows.shape[1]):
            value = 0.0
            for j in range(dofs.shape[1]):
                value += rows[e, c, j]*u[dofs[e, j]]
            for j in range(dofs.shape[1]):
                out[dofs[e, j]] += rows[e, c, j]*value
    return out


@njit(cache=True)
def project(u, dofs, rows, inverse, dt, iterations):
    multipliers = np.zeros((len(dofs), rows.shape[1]))
    alpha = 1/(dt*dt)
    for iteration in range(iterations):
        for seq in range(len(dofs)):
            e = seq if iteration % 2 == 0 else len(dofs)-1-seq
            for c in range(rows.shape[1]):
                value = 0.0
                denom = alpha
                for j in range(dofs.shape[1]):
                    g = rows[e, c, j]
                    value += g*u[dofs[e, j]]
                    denom += inverse[dofs[e, j]]*g*g
                dl = (-value-alpha*multipliers[e, c])/denom
                for j in range(dofs.shape[1]):
                    u[dofs[e, j]] += inverse[dofs[e, j]]*rows[e, c, j]*dl
                multipliers[e, c] += dl
    return u


def stiffness(system):
    ke = np.einsum('nci,ncj->nij', system.rows, system.rows)
    ii = np.broadcast_to(system.dofs[:, :, None], ke.shape).ravel()
    jj = np.broadcast_to(system.dofs[:, None, :], ke.shape).ravel()
    n = system.rest.size
    return coo_matrix((ke.ravel(), (ii, jj)), shape=(n, n)).tocsr()


def reduced_stiffness(system):
    """Assemble only unconstrained columns; avoid a full xyz patient matrix."""
    free=np.flatnonzero(system.free)
    remap=np.full(system.rest.size,-1,dtype=np.int64);remap[free]=np.arange(len(free))
    selected=np.flatnonzero(np.any(system.inverse_mass[system.dofs]>0,axis=0))
    rows=system.rows[:,:,selected];dofs=remap[system.dofs[:,selected]]
    local=np.einsum('nci,ncj->nij',rows,rows)
    ii=np.broadcast_to(dofs[:,:,None],local.shape).ravel()
    jj=np.broadcast_to(dofs[:,None,:],local.shape).ravel();use=(ii>=0)&(jj>=0)
    return coo_matrix((local.ravel()[use],(ii[use],jj[use])),shape=(len(free),len(free))).tocsr(),free


def reference_solve(system, force, dt=None, predictor=None):
    k = stiffness(system)
    rhs = np.asarray(force, dtype=float).ravel().copy()
    if dt is not None:
        mass_dt = np.zeros_like(system.inverse_mass)
        mass_dt[system.free] = 1/(system.inverse_mass[system.free]*dt*dt)
        k = k + diags(mass_dt)
        if predictor is not None:
            rhs += mass_dt * np.asarray(predictor).ravel()
    free = system.free
    u = np.zeros(system.rest.size)
    u[free] = spsolve(k[free][:, free], rhs[free])
    if not np.isfinite(u).all():
        raise FloatingPointError('Reference system is singular or non-finite')
    return u.reshape(-1, 3)


def implicit_step(system, u, velocity, force, dt, iterations=40, retention=0.98):
    flat = np.asarray(u).ravel().copy()
    predictor = flat + retention*dt*np.asarray(velocity).ravel()
    predictor[~system.free] = 0
    predicted = predictor + dt*dt*system.inverse_mass*np.asarray(force).ravel()
    result = project(predicted, system.dofs, system.rows, system.inverse_mass, dt, iterations)
    result[~system.free] = 0
    v = (result-flat)/dt
    return result.reshape(-1, 3), v.reshape(-1, 3)


def residual(system, u, force):
    f = np.asarray(force).ravel()
    balance = internal_force(np.asarray(u).ravel(), system.dofs, system.rows)-f
    return float(np.linalg.norm(balance[system.free])/max(np.linalg.norm(f[system.free]), 1e-30))


def run_pressure(mesh, modulus_kpa, pressure_mmhg, settings, **kwargs):
    from time import perf_counter
    from .xpbd_solver import SolverResult, _add_pressure_forces
    from .vtk_loader import MMHG_TO_PA
    started = perf_counter()
    if settings.steps<1 or settings.dt_seconds<=0:raise ValueError('Positive steps and dt required')
    fixed = np.repeat(mesh.fixed_mask[:, None], 3, axis=1)
    if kwargs.get('constrain_axial', True):
        fixed[:, 2] = True
    system = prepare(mesh.rest_points_m, mesh.tets, modulus_kpa*1000,
                     settings.poisson_ratio, settings.density_kg_m3, fixed)
    u = np.zeros_like(mesh.rest_points_m)
    velocity = u.copy()
    force = u.copy()
    # Explicit reference-area pressure mode; prestress is NOT reconstructed here.
    _add_pressure_forces(mesh.rest_points_m, mesh.pressure_triangles,
        max(0, pressure_mmhg-settings.baseline_pressure_mmhg)*MMHG_TO_PA, -1., force)
    load_steps = kwargs.get('load_steps') or 40
    tolerance = kwargs.get('force_tolerance', 1e-3)
    variant=kwargs.get('projection_variant','scalar')
    if variant not in ('scalar','block','coupled'):raise ValueError('Unknown projection variant')
    if variant=='block':
        from .block_xpbd import prepare_blocks,implicit_step_block
        blocks=prepare_blocks(system,settings.dt_seconds)
    if variant=='coupled':
        from .coupled_xpbd import CoupledLinearXPBD
        coupled=CoupledLinearXPBD(system,settings.dt_seconds,
            rtol=kwargs.get('linear_solver_relative_tolerance',1e-8),
            maxiter=kwargs.get('linear_solver_max_iterations',5000))
    stable = 0
    maximum_step = 0.
    for step in range(settings.steps):
        previous = u.copy()
        fraction = min(1., (step+1)/load_steps)
        if variant=='coupled':
            u,velocity=coupled.step(u,velocity,force*fraction,settings.damping)
        elif variant=='block':
            u,velocity=implicit_step_block(system,u,velocity,force*fraction,
                settings.dt_seconds,settings.iterations,settings.damping,blocks)
        else:
            u, velocity = implicit_step(system, u, velocity, force*fraction,
                settings.dt_seconds, settings.iterations, settings.damping)
        change = float(np.linalg.norm(u-previous, axis=1).max())
        maximum_step = max(maximum_step, change)
        if not np.isfinite(u).all() or np.linalg.norm(u, axis=1).max() > settings.maximum_displacement_m:
            raise FloatingPointError('Verified XPBD exceeded displacement bound')
        if step+1 >= load_steps:
            ratio = residual(system, u, force)
            stable = stable+1 if ratio <= tolerance and change <= settings.convergence_tolerance_m else 0
            if stable >= settings.convergence_window:
                break
    from .continuum_xpbd import deformation_jacobians
    points = mesh.rest_points_m+u
    jac = deformation_jacobians(mesh, points)
    return SolverResult(points_m=points, elapsed_seconds=perf_counter()-started,
        steps_completed=step+1, converged=stable >= settings.convergence_window,
        maximum_step_m=maximum_step, maximum_displacement_m=float(np.linalg.norm(u, axis=1).max()),
        final_step_m=change, minimum_jacobian=float(jac.min()), inverted_tets=int((jac <= 0).sum()),
        relative_volume_change=float(np.sum(jac*mesh.tet_rest_volumes_m3)/np.sum(mesh.tet_rest_volumes_m3)-1),
        force_residual_relative=residual(system, u, force),
        linear_solve_residual_relative=coupled.last_residual if variant=='coupled' else float('nan'),
        linear_solve_iterations=coupled.last_iterations if variant=='coupled' else 0,
        solver_variant='verified_linear_'+variant, pressure_mode='reference_area_incremental_no_prestress')
