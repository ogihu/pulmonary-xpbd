"""Frame-matched trajectories: same 1/240 s frames, same continuous load history p(t).

Every (sub)step evaluates p at its own end time, so XPBD with n substeps and the FEM
reference with a finer step see the identical load history.

Per-frame diagnostics (all unrounded):
  kinetic_energy_j          0.5 sum m |v|^2 over nodes
  velocity_rms_m_s          mass-weighted RMS speed
  inertial_force_ratio      |M (v_new - v_old) / dt| / |f_pressure|        (last (sub)step)
  damping_force_ratio       |M (1 - r) v_old / dt| / |f_pressure|          (r = exp(-5 dt))
  static_difference         |u - u_static|_M / |u_static|_M  (only when p(t) equals the static load)
  frame_change              |u_f - u_{f-1}|_M / |u_f|_M
  step_residual (XPBD)      relative FEM residual of the last substep's own implicit equation,
                            evaluated with the XPBD predictor and dt_sub (needs `fem`)
"""
from __future__ import annotations

import time

import numpy as np


def ramp_hold(pressure_pa: float, ramp_seconds: float):
    if ramp_seconds <= 0:
        return lambda t: float(pressure_pa)
    return lambda t: float(pressure_pa) * min(1., t / ramp_seconds)


def _mass_norm(x, mass):
    return float(np.sqrt(np.sum(mass[:, None] * np.asarray(x).reshape(-1, 3) ** 2)))


def _frame_diagnostics(u, previous, v, v_old, dt, retention, mass, free, force, static_state, at_static_load):
    vf, vo = v[free], v_old[free]
    m = mass[free][:, None]
    reference = max(float(np.linalg.norm(force[free])), 1e-30)
    out = {'kinetic_energy_j': float(0.5 * np.sum(m * vf ** 2)),
           'velocity_rms_m_s': float(np.sqrt(np.sum(m * vf ** 2) / max(float(m.sum()), 1e-30))),
           'inertial_force_ratio': float(np.linalg.norm(m * (vf - vo) / dt)) / reference,
           'damping_force_ratio': float(np.linalg.norm(m * (1 - retention) * vo / dt)) / reference,
           'frame_change': _mass_norm(u - previous, mass) / max(_mass_norm(u, mass), 1e-30)}
    if static_state is not None and at_static_load:
        out['static_difference'] = _mass_norm(u - static_state, mass) / max(_mass_norm(static_state, mass), 1e-30)
    return out


def xpbd_frames(solver, load, frame_dt, frames, iterations, substeps, max_seconds=float('inf'), fem=None,
                static_state=None, static_pressure=None):
    """Returns per-frame displacements, total counts (with per-frame diagnostics) and the first failure."""
    start = time.perf_counter()
    mesh = solver.mesh
    mass = mesh.lumped_mass(solver.contract.density_kg_m3)
    free = ~mesh.fixed
    u = np.zeros_like(mesh.rest)
    v = np.zeros_like(u)
    sub = frame_dt / substeps
    r = solver.contract.retention(sub)
    states, diagnostics, sweeps, done, status, failed_frame = [], [], 0, 0, 'ok', -1
    for frame in range(frames):
        previous = u
        for s in range(substeps):
            p = load(frame * frame_dt + (s + 1) * sub)
            u_old, v_old = u, v
            u, v, info = solver.step(u, v, p, sub, iterations, 1)
            sweeps += info['sweeps']
            if info['status'] != 'ok':
                status, failed_frame = info['status'], frame
                break
            done += 1
        if status != 'ok':
            break
        states.append(u.copy())
        record = _frame_diagnostics(u, previous, v, v_old, sub, r, mass, free, solver.load(u, p), static_state,
                                    static_pressure is not None and p == static_pressure)
        if fem is not None:
            predictor = u_old + r * sub * v_old
            predictor[mesh.fixed] = 0
            record['step_residual'] = fem.residual(u, p, predictor, sub)[1]
        diagnostics.append(record)
        if time.perf_counter() - start > max_seconds:
            status, failed_frame = 'time_exhausted', frame
            break
    counts = solver.counts(sweeps, done)
    counts.update(status=status, failed_frame=failed_frame, frames_completed=len(states),
                  wall_seconds=time.perf_counter() - start, frame_diagnostics=diagnostics)
    return states, counts


def fem_frames(fem, load, frame_dt, frames, substeps, rtol=1e-10, static_state=None, static_pressure=None,
               resume=None, on_frame=None):
    """`resume` = {'u', 'v', 'states', 'diagnostics', 'worst'} continues after len(states) frames;
    `on_frame(u, v, states, diagnostics, worst)` is called after every completed frame (checkpoints)."""
    mesh = fem.mesh
    mass = mesh.lumped_mass(fem.contract.density_kg_m3)
    free = ~mesh.fixed
    u = np.zeros_like(mesh.rest)
    v = np.zeros_like(u)
    sub = frame_dt / substeps
    r = fem.contract.retention(sub)
    states, diagnostics, worst = [], [], 0.
    if resume is not None:
        u, v = np.array(resume['u']), np.array(resume['v'])
        states, diagnostics, worst = list(resume['states']), list(resume['diagnostics']), float(resume['worst'])
    start = time.perf_counter()
    for frame in range(len(states), frames):
        previous = u
        for s in range(substeps):
            v_old = v
            p = load(frame * frame_dt + (s + 1) * sub)
            u, v, info = fem.dynamic_step(u, v, p, sub, rtol=rtol)
            worst = max(worst, info['relative_residual'])
        states.append(u.copy())
        diagnostics.append(_frame_diagnostics(u, previous, v, v_old, sub, r, mass, free, fem.external_force(u, p),
                                              static_state, static_pressure is not None and p == static_pressure))
        if on_frame is not None:
            on_frame(u, v, states, diagnostics, worst)
    return states, {'substeps': substeps, 'step_dt': sub, 'worst_relative_residual': worst,
                    'wall_seconds': time.perf_counter() - start, 'frame_diagnostics': diagnostics}
