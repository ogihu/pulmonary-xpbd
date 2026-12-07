"""Second-generation XPBD with StVK strain constraints, colored Gauss-Seidel order.

Per tetra six rows C = sqrt(V) L^T e(u), D = L L^T (Voigt, engineering shear), so
0.5 |C|^2 is exactly the element StVK energy (Green strain) or the linear energy
(small strain). Compliance is therefore 1; `compliance_scale` c gives alpha~ = c/dt^2
and a fully converged solution equals the FEM with E/c.

`update='standard'`: standard XPBD (lambda increments use the gradient at visit time,
omitting the primary residual; Macklin et al. 2016).
`update='consistent'` (diagnostic): stores each element's applied correction d and solves
(J W J^T + alpha~) lambda = -C + J d_old for the TOTAL multiplier, i.e. the multiplier solve
itself sees the position mismatch; no blending. A converged fixed point satisfies
M (x - x~) = sum J(x)^T lambda. Not a claimed contribution.
`update='bpxpbd'` (prior-work comparator, scalar rows only): Blended Primal XPBD of
Chen et al. (MIG 2023 eqs. 14, 17, 18; C&G 2024 eqs. 16, 19-22, Algorithm 1):
    d_lambda = (-C_d - alpha~ lambda_d) / (grad C_d^T W grad C_d + alpha~)   (standard)
    dx_fp    = (lambda_d + d_lambda) W grad C_d(x_k) - dx_total_d          (eq. 22 local form)
    dx       = zeta W grad C_d d_lambda + (1 - zeta) dx_fp;  dx_total_d += dx
Its multiplier update is the standard one, so it differs from 'consistent' unless the
reconstruction is exact; zeta = 1 is standard XPBD. For the linear model all three agree
to round-off (constant gradients make dx_total_d = lambda_d W grad C_d).

Elements of one color share no node, so a parallel color dispatch has no write
conflicts; a GPU port must still be compared against this code within a stated tolerance.

Kernel status codes: 0 ok, 1 nonfinite, 2 linear_block_failure (nonpositive 6x6 pivot),
3 displacement_bound (finite but beyond the configured bound).
"""
from __future__ import annotations

import time

import numpy as np
from numba import njit

from .contract import CONTRACT, PhysicsContract
from .loads import pressure_force, pressure_force_into
from .mesh import CalibMesh

VA = np.array([0, 1, 2, 0, 1, 0])
VB = np.array([0, 1, 2, 1, 2, 2])
KERNEL_STATUS = {0: 'ok', 1: 'nonfinite', 2: 'linear_block_failure', 3: 'displacement_bound'}
UPDATES = {'standard': 0, 'consistent': 1, 'bpxpbd': 2}


def element_data(rest, tets):
    dm = np.stack([rest[tets[:, i]] - rest[tets[:, 0]] for i in (1, 2, 3)], axis=2)
    inv = np.linalg.inv(dm)
    grad = np.ascontiguousarray(np.concatenate((-inv.sum(axis=1)[:, None, :], inv), axis=1))
    return grad, np.sqrt(np.abs(np.linalg.det(dm)) / 6)


def material_factor(young_pa, poisson):
    mu = young_pa / (2 * (1 + poisson))
    lam = young_pa * poisson / ((1 + poisson) * (1 - 2 * poisson))
    d = np.diag([2 * mu] * 3 + [mu] * 3)
    d[:3, :3] += lam
    return np.ascontiguousarray(np.linalg.cholesky(d).T)


@njit(cache=True)
def element_constraints(e, u, tets, grad, sqrtv, lt, nonlinear, C, J, F, strain, de):
    for a in range(3):
        for b in range(3):
            h = 0.
            for n in range(4):
                h += u[tets[e, n], a] * grad[e, n, b]
            F[a, b] = h + (1. if a == b else 0.)
    for r in range(6):
        a = VA[r]; b = VB[r]
        if nonlinear:
            s = 0.
            for k in range(3):
                s += F[k, a] * F[k, b]
            strain[r] = .5 * (s - 1.) if a == b else s
        else:
            strain[r] = F[a, a] - 1. if a == b else F[a, b] + F[b, a]
        for n in range(4):
            for i in range(3):
                fia = F[i, a] if nonlinear else (1. if i == a else 0.)
                if a == b:
                    de[r, n, i] = grad[e, n, a] * fia
                else:
                    fib = F[i, b] if nonlinear else (1. if i == b else 0.)
                    de[r, n, i] = grad[e, n, a] * fib + fia * grad[e, n, b]
    s = sqrtv[e]
    for c in range(6):
        v = 0.
        for r in range(c, 6):
            v += lt[c, r] * strain[r]
        C[c] = s * v
        for n in range(4):
            for i in range(3):
                v = 0.
                for r in range(c, 6):
                    v += lt[c, r] * de[r, n, i]
                J[c, 3 * n + i] = s * v


@njit(cache=True)
def _solve6(A, rhs, out):
    L = np.zeros((6, 6))
    for i in range(6):
        for j in range(i + 1):
            s = A[i, j]
            for k in range(j):
                s -= L[i, k] * L[j, k]
            if i == j:
                if not s > 0:
                    return False
                L[i, i] = np.sqrt(s)
            else:
                L[i, j] = s / L[j, j]
    y = np.empty(6)
    for i in range(6):
        s = rhs[i]
        for k in range(i):
            s -= L[i, k] * y[k]
        y[i] = s / L[i, i]
    for i in range(5, -1, -1):
        s = y[i]
        for k in range(i + 1, 6):
            s -= L[k, i] * out[k]
        out[i] = s / L[i, i]
    return True


@njit(cache=True)
def project(u, rest, tets, grad, sqrtv, lt, w, order, pointer, alpha, iterations, first_iteration,
            nonlinear, block, update, zeta, symmetric, faces, pressure_pa, follower_update,
            f_applied, f_new, points, dt2, lam, dsc, dbl, displacement_bound):
    """update: 0 standard, 1 consistent, 2 B-PXPBD (scalar only). Returns (status, failing sweep or 0)."""
    consistent = update == 1
    C = np.empty(6); J = np.empty((6, 12)); F = np.empty((3, 3)); strain = np.empty(6)
    de = np.empty((6, 4, 3)); A = np.empty((6, 6)); rhs = np.empty(6); sol = np.empty(6)
    colors = len(pointer) - 1
    for it in range(iterations):
        if follower_update:
            for n in range(len(u)):
                for a in range(3):
                    points[n, a] = rest[n, a] + u[n, a]
            pressure_force_into(points, faces, pressure_pa, f_new)
            for n in range(len(u)):
                if w[n] > 0:
                    for a in range(3):
                        u[n, a] += dt2 * w[n] * (f_new[n, a] - f_applied[n, a])
                for a in range(3):
                    f_applied[n, a] = f_new[n, a]
        reverse = symmetric and (first_iteration + it) % 2 == 1
        for kk in range(colors):
            k = colors - 1 - kk if reverse else kk
            for q in range(pointer[k], pointer[k + 1]):
                e = order[q]
                if block:
                    element_constraints(e, u, tets, grad, sqrtv, lt, nonlinear, C, J, F, strain, de)
                    for c in range(6):
                        for d in range(c + 1):
                            v = 0.
                            for j in range(12):
                                v += J[c, j] * w[tets[e, j // 3]] * J[d, j]
                            A[c, d] = v; A[d, c] = v
                        A[c, c] += alpha
                        if consistent:
                            v = -C[c]
                            for j in range(12):
                                v += J[c, j] * dbl[e, j]
                            rhs[c] = v
                        else:
                            rhs[c] = -C[c] - alpha * lam[e, c]
                    if not _solve6(A, rhs, sol):
                        return 2, it + 1
                    for j in range(12):
                        v = 0.
                        for c in range(6):
                            v += J[c, j] * sol[c]
                        node = tets[e, j // 3]
                        step = w[node] * v
                        if consistent:
                            u[node, j % 3] += step - dbl[e, j]
                            dbl[e, j] = step
                        else:
                            u[node, j % 3] += step
                    for c in range(6):
                        lam[e, c] = sol[c] if consistent else lam[e, c] + sol[c]
                else:
                    for c in range(6):
                        element_constraints(e, u, tets, grad, sqrtv, lt, nonlinear, C, J, F, strain, de)
                        denominator = alpha
                        for j in range(12):
                            denominator += w[tets[e, j // 3]] * J[c, j] * J[c, j]
                        if update == 1:
                            v = -C[c]
                            for j in range(12):
                                v += J[c, j] * dsc[e, c, j]
                            total = v / denominator
                            for j in range(12):
                                node = tets[e, j // 3]
                                step = w[node] * J[c, j] * total
                                u[node, j % 3] += step - dsc[e, c, j]
                                dsc[e, c, j] = step
                            lam[e, c] = total
                        elif update == 2:
                            delta = (-C[c] - alpha * lam[e, c]) / denominator
                            total = lam[e, c] + delta
                            for j in range(12):
                                node = tets[e, j // 3]
                                g = w[node] * J[c, j]
                                step = zeta * g * delta + (1. - zeta) * (g * total - dsc[e, c, j])
                                u[node, j % 3] += step
                                dsc[e, c, j] += step
                            lam[e, c] = total
                        else:
                            delta = (-C[c] - alpha * lam[e, c]) / denominator
                            for j in range(12):
                                node = tets[e, j // 3]
                                u[node, j % 3] += w[node] * J[c, j] * delta
                            lam[e, c] += delta
        for n in range(len(u)):
            for a in range(3):
                if not np.isfinite(u[n, a]):
                    return 1, it + 1
                if abs(u[n, a]) > displacement_bound:
                    return 3, it + 1
    return 0, 0


class XPBD:
    def __init__(self, mesh: CalibMesh, young_kpa: float, model: str = 'stvk', projector: str = 'block',
                 consistent: bool = False, symmetric: bool = True, pressure_update: str = 'iteration',
                 compliance_scale: float = 1.0, contract: PhysicsContract = CONTRACT, order=None,
                 displacement_bound_m: float | None = None, update: str | None = None, zeta: float = 0.5,
                 color_order: str = "fixed_start"):
        if model not in ('stvk', 'linear') or projector not in ('scalar', 'block'):
            raise ValueError('model stvk|linear, projector scalar|block')
        if pressure_update not in ('iteration', 'step') or not compliance_scale > 0:
            raise ValueError('pressure_update iteration|step and positive compliance_scale required')
        update = ('consistent' if consistent else 'standard') if update is None else update
        if update not in UPDATES:
            raise ValueError('update standard|consistent|bpxpbd')
        if update == 'bpxpbd' and (projector != 'scalar' or not 0 <= zeta <= 1):
            raise ValueError('B-PXPBD is defined per scalar constraint (projector=scalar) with 0 <= zeta <= 1')
        if color_order not in ("fixed_start", "alternate_start"):
            raise ValueError("color_order must be fixed_start or alternate_start")
        if color_order == "alternate_start" and not symmetric:
            raise ValueError("alternate_start requires symmetric sweeps")
        self.color_order = color_order
        self.mesh, self.contract, self.model, self.projector = mesh, contract, model, projector
        self.update, self.zeta = update, float(zeta) if update == 'bpxpbd' else None
        consistent = update == 'consistent'
        self.consistent, self.symmetric, self.compliance_scale = consistent, bool(symmetric), float(compliance_scale)
        self.nonlinear = model == 'stvk'
        self.follower = self.nonlinear
        self.pressure_update = pressure_update if self.follower else 'step'
        extent = float(np.linalg.norm(mesh.rest.max(axis=0) - mesh.rest.min(axis=0)))
        self.displacement_bound_m = 0.25 * extent if displacement_bound_m is None else float(displacement_bound_m)
        self.grad, self.sqrtv = element_data(mesh.rest, mesh.tets)
        self.lt = material_factor(float(young_kpa) * 1000, contract.poisson)
        self.w = mesh.inverse_mass(contract.density_kg_m3)
        self.order, self.pointer = mesh.coloring() if order is None else order
        ne = len(mesh.tets)
        self.lam = np.zeros((ne, 6))
        stored = update != 'standard'
        self.dsc = np.zeros((ne if stored and projector == 'scalar' else 1, 6, 12))
        self.dbl = np.zeros((ne if stored and projector == 'block' else 1, 12))
        self.unit_dead_load = pressure_force(mesh.rest, mesh.faces, 1.0)
        self._f_new = np.zeros_like(mesh.rest)
        self._points = np.zeros_like(mesh.rest)

    @staticmethod
    def estimate_bytes(nodes: int, tets: int, consistent: bool, projector: str) -> int:
        """Solver state only (FP64); excludes the FEM reference and Python overhead.
        `consistent` means any update that stores per-element corrections (consistent, bpxpbd)."""
        per_tet = 4 * 8 + 12 * 3 * 8 + 8 + 6 * 8
        if consistent:
            per_tet += (6 * 12 if projector == 'scalar' else 12) * 8
        return int(tets * per_tet + nodes * 3 * 8 * 8)

    def sweep_phase(self, substep_index: int) -> int:
        """First color direction within this frame; each sweep then alternates."""
        return substep_index % 2 if self.color_order == "alternate_start" else 0

    def describe(self) -> dict:
        return {'model': self.model, 'projector': self.projector, 'update': self.update, 'zeta': self.zeta,
                'consistent': self.consistent,
                'symmetric_color_order': self.symmetric, 'color_order': self.color_order, 'pressure_update': self.pressure_update,
                'compliance_scale': self.compliance_scale, 'colors': int(len(self.pointer) - 1),
                'displacement_bound_m': self.displacement_bound_m}

    def load(self, u, pressure_pa):
        if self.follower:
            return pressure_force(self.mesh.rest + u, self.mesh.faces, pressure_pa)
        return self.unit_dead_load * pressure_pa

    def begin(self, u, v, pressure_pa, dt, retention=None):
        """Predictor, inertial target and reset multipliers; returns (x, predictor, applied load)."""
        r = self.contract.retention(dt) if retention is None else retention
        predictor = np.asarray(u, dtype=float).reshape(-1, 3) + r * dt * np.asarray(v, dtype=float).reshape(-1, 3)
        predictor[self.mesh.fixed] = 0
        applied = self.load(predictor, pressure_pa)
        x = predictor + dt * dt * self.w[:, None] * applied
        self.lam[:] = 0; self.dsc[:] = 0; self.dbl[:] = 0
        return x, predictor, applied

    def iterate(self, x, applied, pressure_pa, dt, iterations, first_iteration=0):
        """Sweeps in place; returns (status name, 1-based failing sweep or 0)."""
        code, sweep = project(x, self.mesh.rest, self.mesh.tets, self.grad, self.sqrtv, self.lt, self.w, self.order,
                              self.pointer, self.compliance_scale / dt**2, int(iterations), int(first_iteration),
                              self.nonlinear, self.projector == 'block', UPDATES[self.update],
                              self.zeta if self.zeta is not None else 1., self.symmetric,
                              self.mesh.faces, float(pressure_pa), self.follower and self.pressure_update == 'iteration',
                              applied, self._f_new, self._points, dt * dt, self.lam, self.dsc, self.dbl,
                              self.displacement_bound_m)
        return KERNEL_STATUS[int(code)], int(sweep)

    def counts(self, sweeps, substeps=0) -> dict:
        """Operation counts. `dispatch_estimate` is a planning figure for a GPU port (one launch per
        color per sweep, one per in-sweep pressure update, three per substep for predictor/load,
        inertial target and velocity); it is not a measured launch count."""
        ne = len(self.mesh.tets)
        colors = int(len(self.pointer) - 1)
        per_iteration_pressure = self.follower and self.pressure_update == 'iteration'
        return {'sweeps': int(sweeps), 'substeps': int(substeps), 'element_visits': int(sweeps * ne),
                'row_evaluations': int(sweeps * ne * (6 if self.projector == 'scalar' else 1)),
                'block_solves_6x6': int(sweeps * ne) if self.projector == 'block' else 0,
                'pressure_evaluations': int(sweeps if per_iteration_pressure else 0),
                'velocity_updates': int(substeps),
                'dispatch_estimate': int(sweeps * (colors + per_iteration_pressure) + 3 * substeps)}

    def step(self, u, v, pressure_pa, dt, iterations, substeps=1, retention=None):
        """One frame of length dt split into equal substeps; returns (u, v, info with kernel status)."""
        start = time.perf_counter()
        sub = dt / substeps
        u = np.asarray(u, dtype=float).reshape(-1, 3).copy()
        v = np.asarray(v, dtype=float).reshape(-1, 3).copy()
        loads, sweeps, status, failed_at, done = 0, 0, 'ok', 0, 0
        for substep_index in range(substeps):
            x, _, applied = self.begin(u, v, pressure_pa, sub, retention)
            loads += 1
            status, failed = self.iterate(x, applied, pressure_pa, sub, iterations,
                                          first_iteration=self.sweep_phase(substep_index))
            if status != 'ok':
                sweeps += failed
                failed_at, u = sweeps, x
                break
            sweeps += iterations
            x[self.mesh.fixed] = 0
            v = (x - u) / sub
            u = x
            done += 1
        info = self.counts(sweeps, done)
        info['pressure_evaluations'] += loads if self.follower else 0
        info.update(color_order=self.color_order, status=status, failed_at_sweep=int(failed_at), wall_seconds=time.perf_counter() - start)
        return u, v, info

    def quasi_static_fixed_point(self, pressure_pa, map_dt, iterations, residual_fn, u0=None, ramp_maps=24,
                                 residual_tolerance=1e-8, change_tolerance=1e-10, check_every=1,
                                 max_maps=20000, max_seconds=float('inf'), anderson=0,
                                 stagnation_window=50, stagnation_reduction=0.9):
        """Fixed point of the zero-velocity map u -> step(u, v=0, map_dt, iterations).

        A separate solution procedure for the equilibrium only: any steady state of the damped
        dynamics is such a fixed point, but map counts and transients are NOT the dynamic
        trajectory and must not be read as its cost or response. Success requires the external
        `residual_fn(u)` (e.g. the static FEM residual) below tolerance, the map change below
        tolerance, a finite state and positive Jacobians; state change alone never passes.
        """
        from .metrics import jacobians
        start = time.perf_counter()
        u = np.zeros_like(self.mesh.rest) if u0 is None else np.array(u0, dtype=float).reshape(-1, 3)
        zero = np.zeros_like(u)
        history_u, history_r, trace = [], [], []
        maps, sweeps, status = 0, 0, 'budget_exhausted'
        best = float('inf')
        since_best = 0
        for maps in range(1, max_maps + 1):
            load = pressure_pa * min(1., maps / max(ramp_maps, 1))
            mapped, _, step_info = self.step(u, zero, load, map_dt, iterations, 1, retention=0.)
            sweeps += step_info['sweeps']
            if step_info['status'] != 'ok':
                status, u = step_info['status'], mapped
                break
            difference = mapped - u
            change = float(np.abs(difference).max()) / max(float(np.abs(mapped).max()), 1e-30)
            if maps >= ramp_maps and maps % check_every == 0:
                residual = float(residual_fn(mapped))
                jmin = float(jacobians(self.mesh, mapped).min())
                trace.append({'maps': maps, 'change': change, 'residual': residual, 'minimum_jacobian': jmin,
                              'seconds': time.perf_counter() - start})
                if jmin <= 0:
                    status, u = 'inversion', mapped
                    break
                if residual <= residual_tolerance and change <= change_tolerance:
                    status, u = 'converged', mapped
                    break
                if residual < stagnation_reduction * best:
                    best, since_best = residual, 0
                else:
                    since_best += 1
                    if since_best >= stagnation_window:
                        status, u = 'stagnated', mapped
                        break
            if time.perf_counter() - start > max_seconds:
                status, u = 'time_exhausted', mapped
                break
            if anderson and maps >= ramp_maps:
                history_u.append(mapped.ravel().copy()); history_r.append(difference.ravel().copy())
                if len(history_u) > anderson + 1:
                    history_u.pop(0); history_r.pop(0)
                if len(history_r) >= 2:
                    dr = np.diff(np.array(history_r), axis=0).T
                    du = np.diff(np.array(history_u), axis=0).T
                    gamma, *_ = np.linalg.lstsq(dr, difference.ravel(), rcond=None)
                    candidate = (mapped.ravel() - du @ gamma).reshape(-1, 3)
                    candidate[self.mesh.fixed] = 0
                    u = candidate if np.isfinite(candidate).all() else mapped
                    continue
            u = mapped
        info = self.counts(sweeps, maps)
        info.update(status=status, maps=maps, map_dt=map_dt, iterations_per_map=int(iterations),
                    anderson_depth=int(anderson), trace=trace, wall_seconds=time.perf_counter() - start,
                    procedure='zero_velocity_fixed_point_not_dynamic_trajectory')
        return u, info


