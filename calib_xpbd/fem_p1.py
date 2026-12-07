"""Same-physics P1 FEM reference: static equilibrium and one implicit-Euler frame.

StVK + follower pressure reuses the verified fused kernels of `src.fast_fem_kernels`
(FP64, read-only import). The linear variant uses the `src.verified_linear` rows with a
dead reference-area load. Equation solved (free DOFs only):
    M/dt² (u - predictor) + grad U(u) - f_pressure(u) = 0      (static: no inertial term)
"""
from __future__ import annotations

import time

import numpy as np
from scipy.sparse import diags
from scipy.sparse.linalg import LinearOperator, gmres, splu

from .contract import CONTRACT, PhysicsContract
from .loads import pressure_force
from .mesh import CalibMesh


class P1FEM:
    def __init__(self, mesh: CalibMesh, young_kpa: float, model: str = 'stvk',
                 contract: PhysicsContract = CONTRACT, preconditioner: str = 'auto'):
        from src.verified_linear import prepare, stiffness
        if model not in ('stvk', 'linear'):
            raise ValueError('model must be stvk or linear')
        self.mesh, self.model, self.contract = mesh, model, contract
        self.young_pa = float(young_kpa) * 1000
        fixed3 = np.repeat(mesh.fixed[:, None], 3, axis=1)
        self.linear = prepare(mesh.rest, mesh.tets, self.young_pa, contract.poisson, contract.density_kg_m3, fixed3)
        self.mass = mesh.lumped_mass(contract.density_kg_m3)
        self.free = np.flatnonzero(~fixed3.ravel())
        self.stiffness_free = stiffness(self.linear)[self.free][:, self.free].tocsc()
        if model == 'stvk':
            from src.fast_fem_kernels import FastStVK
            self.kernel = FastStVK(mesh.rest, mesh.tets, mesh.faces, self.young_pa, contract.poisson)
        self.unit_dead_load = pressure_force(mesh.rest, mesh.faces, 1.0)
        self.kind = ('lu' if len(self.free) <= 120_000 else 'amg') if preconditioner == 'auto' else preconditioner
        self._factor_dt = 'unset'
        self._pre = None

    def _full(self, value):
        out = np.zeros(self.mesh.rest.size)
        out[self.free] = value
        return out.reshape(-1, 3)

    def _mass_dt(self, dt):
        return np.zeros(len(self.free)) if dt is None else np.repeat(self.mass, 3)[self.free] / dt**2

    def external_force(self, u, pressure_pa):
        if self.model == 'linear':
            return self.unit_dead_load * pressure_pa
        return pressure_force(self.mesh.rest + u, self.mesh.faces, pressure_pa)

    def gradient(self, u, pressure_pa):
        """grad U(u) - f_pressure(u) over all DOFs, plus the minimum Jacobian."""
        u = np.asarray(u, dtype=float).reshape(-1, 3)
        if self.model == 'linear':
            from src.verified_linear import internal_force
            g = internal_force(u.ravel(), self.linear.dofs, self.linear.rows) - (self.unit_dead_load * pressure_pa).ravel()
            return g, float('nan')
        _, g, j = self.kernel.evaluate(u, pressure_pa)
        return g.ravel().copy(), float(j.min())

    def residual(self, u, pressure_pa, predictor=None, dt=None):
        """Relative residual with the FullReference denominator |M/dt² predictor + f_ext|."""
        u = np.asarray(u, dtype=float).reshape(-1, 3)
        g, jmin = self.gradient(u, pressure_pa)
        massdt = self._mass_dt(dt)
        pred = np.zeros(len(self.free)) if predictor is None else np.asarray(predictor).ravel()[self.free]
        r = massdt * (u.ravel()[self.free] - pred) + g[self.free]
        denominator = np.linalg.norm(massdt * pred + self.external_force(u, pressure_pa).ravel()[self.free])
        return r, float(np.linalg.norm(r) / max(denominator, 1e-30)), jmin

    def _preconditioner(self, dt):
        if self._factor_dt == dt:
            return self._pre
        matrix = (self.stiffness_free + diags(self._mass_dt(dt))).tocsc()
        if self.kind == 'lu':
            factor = splu(matrix)
            self._pre = LinearOperator(matrix.shape, matvec=factor.solve, dtype=float)
        elif self.kind == 'amg':
            import pyamg
            from src.fem_discretization import rigid_modes
            free_nodes = np.flatnonzero(~self.mesh.fixed)
            solver = pyamg.smoothed_aggregation_solver(matrix.tocsr(), B=rigid_modes(self.mesh.rest[free_nodes]),
                                                       max_coarse=100, max_levels=12, symmetry='symmetric')
            self._pre = solver.aspreconditioner(cycle='V')
        else:
            raise ValueError('Unknown preconditioner')
        self._factor_dt = dt
        return self._pre

    def _tangent(self, u, pressure_pa, massdt):
        if self.model == 'linear':
            matrix = self.stiffness_free
            return LinearOperator(matrix.shape, matvec=lambda x: massdt * x + matrix @ x, dtype=float)
        self.kernel.evaluate(u, pressure_pa)
        direction = np.zeros_like(self.mesh.rest)

        def matvec(x):
            direction.ravel()[self.free] = x
            return massdt * x + self.kernel.tangent(direction).ravel()[self.free]
        return LinearOperator((len(self.free), len(self.free)), matvec=matvec, dtype=float)

    def solve(self, pressure_pa, predictor=None, dt=None, u0=None, rtol=1e-10, max_newton=40, roundoff_floor=1e-8):
        """Newton-GMRES with a linear-elastic preconditioner and residual line search.

        If the line search can no longer reduce a residual already below `roundoff_floor`,
        the state is returned with `roundoff_limited=True` instead of failing.
        """
        start = time.perf_counter()
        u = np.zeros_like(self.mesh.rest) if u0 is None else np.array(u0, dtype=float).reshape(-1, 3)
        massdt = self._mass_dt(dt)
        pre = self._preconditioner(dt)
        linear_iterations = 0
        r, rel, jmin = self.residual(u, pressure_pa, predictor, dt)
        for newton in range(max_newton + 1):
            if rel <= rtol and (self.model == 'linear' or jmin > 0):
                return u, {'relative_residual': rel, 'newton_iterations': newton, 'gmres_iterations': linear_iterations,
                           'minimum_jacobian': jmin, 'roundoff_limited': False, 'wall_seconds': time.perf_counter() - start}
            if newton == max_newton:
                break
            operator = self._tangent(u, pressure_pa, massdt)
            counter = {'n': 0}
            delta, info = gmres(operator, -r, M=pre, rtol=max(1e-13, min(1e-4, 1e-2 * rel)), atol=0., restart=60,
                                maxiter=40, callback=lambda _: counter.__setitem__('n', counter['n'] + 1),
                                callback_type='pr_norm')
            linear_iterations += counter['n']
            if info < 0 or not np.isfinite(delta).all():
                raise RuntimeError(f'GMRES failed ({info})')
            fraction = 1.
            while fraction >= 1 / 1024:
                trial = u + fraction * self._full(delta)
                r_trial, rel_trial, j_trial = self.residual(trial, pressure_pa, predictor, dt)
                if rel_trial < rel and (self.model == 'linear' or j_trial > 0):
                    break
                fraction *= .5
            else:
                if rel <= roundoff_floor and (self.model == 'linear' or jmin > 0):
                    return u, {'relative_residual': rel, 'newton_iterations': newton, 'gmres_iterations': linear_iterations,
                               'minimum_jacobian': jmin, 'roundoff_limited': True, 'wall_seconds': time.perf_counter() - start}
                raise RuntimeError(f'Line search failed at relative residual {rel:.3e}')
            u, r, rel, jmin = trial, r_trial, rel_trial, j_trial
        raise RuntimeError(f'Newton limit reached at relative residual {rel:.3e}')

    def static(self, pressure_pa, increments=4, rtol=1e-10):
        u, info = np.zeros_like(self.mesh.rest), {}
        for k in range(1, increments + 1):
            u, info = self.solve(pressure_pa * k / increments, u0=u, rtol=rtol if k == increments else max(rtol, 1e-8))
        info['increments'] = increments
        return u, info

    def dynamic_step(self, u, v, pressure_pa, dt, rtol=1e-10):
        u = np.asarray(u, dtype=float).reshape(-1, 3)
        predictor = u + self.contract.retention(dt) * dt * np.asarray(v, dtype=float).reshape(-1, 3)
        predictor[self.mesh.fixed] = 0
        new, info = self.solve(pressure_pa, predictor=predictor, dt=dt, u0=u, rtol=rtol)
        return new, (new - u) / dt, info
