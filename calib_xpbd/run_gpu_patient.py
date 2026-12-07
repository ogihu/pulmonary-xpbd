"""Patient CPU-GPU parity and short GPU cost/stability measurement (no FEM accuracy here).

Stage `parity`: one frame, n = 32, k = 4, 10 mmHg applied instantly (the probe setting), every
variant; CPU vs GPU FP64 and FP32: displacement and velocity (mass-weighted relative and
max absolute), the GPU pressure kernel at the CPU end state, per-element Jacobians and the
kernel status. Port-agreement limits are fixed below before evaluation; they are not FEM
accuracy limits. Port agreement and validity of the state (finite, kernel ok, min J > 0)
are recorded separately: an inverted state reproduced on both devices is agreement.
The first run (gpu_parity_p09_20261104T131440.json) used one combined flag and is superseded.
Stage `short`: GPU only, a few frames of the 0.1 s ramp; per-frame status, minimum Jacobian,
maximum displacement and GPU wall time per sweep, to size the main runs. A short window
inside the ramp does not replace the full protocol.

    python -B -m calib_xpbd.run_gpu_patient --stage parity
    python -B -m calib_xpbd.run_gpu_patient --stage short --frames 8
"""
from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timezone

import numpy as np

from . import RESULT_ROOT
from .contract import CONTRACT, code_digest
from .gates import VARIANTS, criteria_digest
from .gpu import GPUXPBD
from .guard import memory_bytes, require_idle
from .loads import pressure_force
from .mesh import load_patient
from .metrics import error_decomposition, jacobians
from .trajectory import ramp_hold
from .xpbd_stvk import XPBD

PARITY_LIMITS = {'float64': 1e-9, 'float32': 1e-3}
SHORT_PLAN = ({'substeps': 32, 'variants': [v['name'] for v in VARIANTS]},
              {'substeps': 16, 'variants': ['standard_block', 'standard_scalar', 'bpxpbd_scalar']})
SWEEPS = 4


def make_solver(mesh, young, variant):
    return XPBD(mesh, young, 'stvk', variant['projector'], update=variant['update'], zeta=variant.get('zeta', 0.5))


def parity(mesh, young, pressure, dtypes):
    frame, mass = CONTRACT.frame_dt_s, mesh.lumped_mass(CONTRACT.density_kg_m3)
    zero = np.zeros_like(mesh.rest)
    cases = []
    for variant in VARIANTS:
        cpu = make_solver(mesh, young, variant)
        u, v, info = cpu.step(zero, zero, pressure, frame, SWEEPS, 32)
        j_cpu = jacobians(mesh, u)
        reference_force = pressure_force(mesh.rest + u, mesh.faces, pressure)
        case = {'variant': variant['name'], 'cpu': {k: info[k] for k in ('status', 'failed_at_sweep', 'sweeps',
                                                                          'substeps', 'wall_seconds')},
                'cpu_minimum_jacobian': float(j_cpu.min()), 'gpu': {}}
        for dtype in dtypes:
            gpu = GPUXPBD(cpu, dtype)
            try:
                gu, gv, ginfo = gpu.step(zero, zero, pressure, frame, SWEEPS, 32)
                force = gpu.pressure(u, pressure)
                memory = gpu.device_memory()
            finally:
                gpu.close()
            finite = bool(np.isfinite(gu).all() and np.isfinite(gv).all())
            j_gpu = jacobians(mesh, gu) if finite else None
            entry = {'status': ginfo['status'], 'failed_at_sweep': ginfo['failed_at_sweep'],
                     'wall_seconds': ginfo['wall_seconds'], 'device_memory': memory,
                     'pressure_kernel_max_relative': float(np.abs(force - reference_force).max()
                                                           / max(np.abs(reference_force).max(), 1e-30))}
            if finite:
                entry.update(
                    displacement_relative_mass=error_decomposition(gu, u, mesh, mass)['relative_total'],
                    velocity_relative_mass=error_decomposition(gv, v, mesh, mass)['relative_total'],
                    displacement_max_abs_m=float(np.abs(gu - u).max()),
                    minimum_jacobian=float(j_gpu.min()), jacobian_max_abs_difference=float(np.abs(j_gpu - j_cpu).max()))
            limit = PARITY_LIMITS[dtype]
            entry['port_agreement'] = bool(finite and entry['status'] == info['status']
                                           and entry['displacement_relative_mass'] <= limit
                                           and entry['velocity_relative_mass'] <= limit
                                           and entry['pressure_kernel_max_relative'] <= limit
                                           and entry['jacobian_max_abs_difference'] <= limit)
            entry['state_valid'] = bool(finite and entry['status'] == 'ok' and entry['minimum_jacobian'] > 0)
            case['gpu'][dtype] = entry
            print(f"{variant['name']:18s} {dtype}: {entry['status']} disp {entry.get('displacement_relative_mass', float('nan')):.2e} "
                  f"vel {entry.get('velocity_relative_mass', float('nan')):.2e} p {entry['pressure_kernel_max_relative']:.2e} "
                  f"dJ {entry.get('jacobian_max_abs_difference', float('nan')):.2e} gpu {entry['wall_seconds']:.2f}s "
                  f"cpu {info['wall_seconds']:.2f}s -> agreement {entry['port_agreement']}, "
                  f"state valid {entry['state_valid']} (min J {entry.get('minimum_jacobian', float('nan')):.3f})", flush=True)
        cases.append(case)
    return cases


def short(mesh, young, pressure, frames, dtypes, plans=SHORT_PLAN):
    frame = CONTRACT.frame_dt_s
    load = ramp_hold(pressure, 0.1)
    names = {v['name']: v for v in VARIANTS}
    runs = []
    for plan in plans:
        n = plan['substeps']
        for name in plan['variants']:
            cpu = make_solver(mesh, young, names[name])
            for dtype in dtypes:
                gpu = GPUXPBD(cpu, dtype)
                u = v = np.zeros_like(mesh.rest)
                per_frame, sweeps, seconds, status = [], 0, 0., 'ok'
                try:
                    for f in range(frames):
                        for s in range(n):
                            u, v, info = gpu.step(u, v, load(f * frame + (s + 1) * frame / n), frame / n, SWEEPS, 1)
                            sweeps += info['sweeps']
                            seconds += info['wall_seconds']
                            if info['status'] != 'ok':
                                status = info['status']
                                break
                        jmin = float(jacobians(mesh, u).min()) if np.isfinite(u).all() else None
                        per_frame.append({'frame': f + 1, 'status': status, 'minimum_jacobian': jmin,
                                          'max_displacement_m': float(np.abs(u).max()) if jmin is not None else None})
                        if status != 'ok' or jmin is None or jmin <= 0:
                            status = status if status != 'ok' else 'inversion'
                            break
                    memory = gpu.device_memory()
                finally:
                    gpu.close()
                valid = [p for p in per_frame if p['status'] == 'ok' and p['minimum_jacobian'] is not None
                         and p['minimum_jacobian'] > 0]
                run = {'variant': name, 'dtype': dtype, 'substeps': n, 'sweeps_per_substep': SWEEPS, 'status': status,
                       'frames_completed': len(valid), 'sweeps': sweeps,
                       'gpu_seconds': seconds, 'gpu_seconds_per_sweep': seconds / max(sweeps, 1),
                       'per_frame': per_frame, 'device_memory': memory}
                runs.append(run)
                print(f"n={n:<3d} {name:18s} {dtype}: {status}, {run['frames_completed']}/{frames} frames, "
                      f"{run['gpu_seconds_per_sweep'] * 1e3:.2f} ms/sweep", flush=True)
    return runs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--stage', choices=['parity', 'short'], required=True)
    parser.add_argument('--patient', type=int, default=9)
    parser.add_argument('--frames', type=int, default=8)
    parser.add_argument('--dtypes', nargs='+', default=['float64', 'float32'])
    parser.add_argument('--substeps', type=int, nargs='+', help='override the short plan')
    parser.add_argument('--variants', nargs='+', help='with --substeps: variant names (default all)')
    parser.add_argument('--young-kpa', type=float, default=206)
    parser.add_argument('--pressure-mmhg', type=float, default=10)
    args = parser.parse_args()
    require_idle()
    mesh = load_patient(args.patient)
    pressure = CONTRACT.pressure_pa(args.pressure_mmhg)
    out = RESULT_ROOT / 'gpu_patient'
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"gpu_{args.stage}_p{args.patient:02d}_{datetime.now().strftime('%Y%m%dT%H%M%S')}.json"
    record = {'stage': args.stage, 'mesh': mesh.summary(), 'young_kpa': args.young_kpa,
              'pressure_mmhg': args.pressure_mmhg, 'sweeps_per_substep': SWEEPS, 'parity_limits': PARITY_LIMITS,
              'contract_digest': CONTRACT.digest(), 'code_digest': code_digest(), 'criteria_digest': criteria_digest(),
              'started_utc': datetime.now(timezone.utc).isoformat()}
    start = time.perf_counter()
    if args.stage == 'parity':
        record['cases'] = parity(mesh, args.young_kpa, pressure, args.dtypes)
        record['port_agreement'] = {d: all(c['gpu'][d]['port_agreement'] for c in record['cases']) for d in args.dtypes}
        record['note'] = 'port_agreement compares GPU with CPU; state_valid judges the state itself (both devices agree)'
    else:
        record['frames'] = args.frames
        record['load'] = '0.1 s ramp to the target pressure, then hold'
        plans = SHORT_PLAN if not args.substeps else tuple(
            {'substeps': n, 'variants': args.variants or [v['name'] for v in VARIANTS]} for n in args.substeps)
        record['plan'] = plans
        record['runs'] = short(mesh, args.young_kpa, pressure, args.frames, args.dtypes, plans)
    record.update(host_memory=memory_bytes(), wall_seconds=time.perf_counter() - start,
                  finished_utc=datetime.now(timezone.utc).isoformat())
    path.write_text(json.dumps(record, indent=2, default=float), encoding='utf-8')
    print(path)


if __name__ == '__main__':
    main()
