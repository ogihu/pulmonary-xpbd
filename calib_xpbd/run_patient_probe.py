"""Patient time/memory probe: one small configuration per variant, then run-size estimates.

Measures (patient 9 by default): mesh geometry distributions and step numbers for substeps
{8, 16, 32}; FEM setup, one implicit-Euler step per dt_sub and the static solve; XPBD wall
time per sweep for each variant on ONE configuration (one frame, n = 8, k = 4) after a
tube warm-up that absorbs the JIT compile; peak working set after each part. The
estimates extrapolate measured seconds per sweep / per FEM step linearly and are planning
figures, not results. Not a gate run: criteria need not be frozen yet.

    python -B -m calib_xpbd.run_patient_probe --patient 9
"""
from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timezone

import numpy as np

from . import RESULT_ROOT
from .contract import CONTRACT, code_digest
from .fem_p1 import P1FEM
from .gates import CRITERIA, VARIANTS, criteria_digest
from .geometry import mesh_diagnostics
from .guard import memory_bytes, require_idle
from .mesh import load_patient, tube
from .xpbd_stvk import XPBD

SUBSTEPS = (8, 16, 32)
SWEEPS = (1, 4, 16)
PROBE_SUBSTEPS, PROBE_SWEEPS = 8, 4


def make_solver(mesh, young, variant):
    return XPBD(mesh, young, 'stvk', variant['projector'], update=variant['update'], zeta=variant.get('zeta', 0.5))


def warm_up(young, pressure):
    mesh = tube()
    zero = np.zeros_like(mesh.rest)
    for variant in VARIANTS:
        make_solver(mesh, young, variant).step(zero, zero, pressure, CONTRACT.frame_dt_s / 8, 2, 2)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--patient', type=int, default=9)
    parser.add_argument('--young-kpa', type=float, default=206)
    parser.add_argument('--pressure-mmhg', type=float, default=10)
    parser.add_argument('--allow-concurrent', action='store_true')
    parser.add_argument('--xpbd-substeps', type=int, nargs='+', default=[PROBE_SUBSTEPS])
    parser.add_argument('--skip-fem', action='store_true')
    args = parser.parse_args()
    require_idle(args.allow_concurrent)
    frame = CONTRACT.frame_dt_s
    pressure = CONTRACT.pressure_pa(args.pressure_mmhg)
    out = RESULT_ROOT / 'r1_probe'
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"probe_p{args.patient:02d}_{datetime.now().strftime('%Y%m%dT%H%M%S')}.json"
    record = {'purpose': 'time/memory probe before sizing patient runs (planning figures)',
              'patient': args.patient, 'young_kpa': args.young_kpa, 'pressure_mmhg': args.pressure_mmhg,
              'criteria_version': CRITERIA['version'], 'criteria_digest': criteria_digest(),
              'contract_digest': CONTRACT.digest(), 'code_digest': code_digest(),
              'started_utc': datetime.now(timezone.utc).isoformat(), 'memory': {}}

    def save():
        path.write_text(json.dumps(record, indent=2, default=float), encoding='utf-8')

    start = time.perf_counter()
    mesh = load_patient(args.patient)
    record['mesh'] = mesh.summary()
    record['mesh_load_seconds'] = time.perf_counter() - start
    record['memory']['after_mesh'] = memory_bytes()
    start = time.perf_counter()
    record['geometry'] = mesh_diagnostics(mesh, frame, SUBSTEPS, pressure, args.young_kpa * 1e3, CONTRACT.density_kg_m3)
    record['geometry_stiff'] = {s['substeps']: s['stiffness_number_wall'] for s in
                                mesh_diagnostics(mesh, frame, SUBSTEPS, pressure, 1640e3,
                                                 CONTRACT.density_kg_m3)['steps']}
    record['geometry_seconds'] = time.perf_counter() - start
    save()
    print(f"geometry: wall thickness p0/p50 {record['geometry']['wall_thickness_m']['p0']:.3e}/"
          f"{record['geometry']['wall_thickness_m']['p50']:.3e} m", flush=True)

    warm_up(args.young_kpa, pressure)
    record['xpbd'] = []
    zero = np.zeros_like(mesh.rest)
    for substeps in args.xpbd_substeps:
        for variant in VARIANTS:
            solver = make_solver(mesh, args.young_kpa, variant)
            u, _, info = solver.step(zero, zero, pressure, frame, PROBE_SWEEPS, substeps)
            sweeps = max(info['sweeps'], 1)
            entry = {'variant': variant['name'], 'configuration': {'substeps': substeps, 'sweeps': PROBE_SWEEPS},
                     'status': info['status'], 'counts': {k: v for k, v in info.items() if k != 'status'},
                     'seconds_per_sweep': info['wall_seconds'] / sweeps, 'memory': memory_bytes(),
                     'max_displacement_m': float(np.abs(u).max()) if np.isfinite(u).all() else None}
            record['xpbd'].append(entry)
            save()
            print(f"n={substeps:<3d} {variant['name']:18s} {info['status']} at sweep {info['failed_at_sweep']}: "
                  f"{entry['seconds_per_sweep']:.4f} s/sweep, max |u| {entry['max_displacement_m']}", flush=True)
    if args.skip_fem:
        record['finished_utc'] = datetime.now(timezone.utc).isoformat()
        save()
        print(path)
        return

    start = time.perf_counter()
    fem = P1FEM(mesh, args.young_kpa, 'stvk')
    record['fem'] = {'setup_seconds': time.perf_counter() - start, 'preconditioner': fem.kind, 'steps': []}
    for n in SUBSTEPS:
        dt = frame / n
        start = time.perf_counter()
        _, _, info = fem.dynamic_step(zero, zero, pressure, dt)
        record['fem']['steps'].append({'substeps': n, 'dt_s': dt, 'first_step_seconds_incl_factor': time.perf_counter() - start,
                                       'newton': info['newton_iterations'], 'gmres': info['gmres_iterations'],
                                       'relative_residual': info['relative_residual']})
        start = time.perf_counter()
        fem.dynamic_step(zero, zero, pressure, dt)
        record['fem']['steps'][-1]['repeat_step_seconds'] = time.perf_counter() - start
        record['memory'][f'after_fem_dt_{n}'] = memory_bytes()
        save()
        print(f"FEM dt=frame/{n}: {record['fem']['steps'][-1]['repeat_step_seconds']:.1f} s/step", flush=True)
    start = time.perf_counter()
    _, static_info = fem.static(pressure)
    record['fem']['static'] = {'seconds': time.perf_counter() - start, **static_info}
    record['memory']['after_fem_static'] = memory_bytes()
    save()

    record['estimates'] = estimates(record)
    record['finished_utc'] = datetime.now(timezone.utc).isoformat()
    save()
    for line in record['estimates']['lines']:
        print(line)
    print(path)


def estimates(record):
    """Linear extrapolations; FEM step cost taken from the repeated (factor-reused) step."""
    frames = 48
    fem_step = {s['substeps']: s['repeat_step_seconds'] for s in record['fem']['steps']}
    dynamic = CRITERIA['dynamic_identity']
    static = CRITERIA['static_identity']
    out = {'frames_assumed': frames, 'fem_reference_trajectory_seconds': {}, 'xpbd': {}, 'lines': []}
    for n, seconds in fem_step.items():
        out['fem_reference_trajectory_seconds'][n] = frames * n * seconds
    out['lines'].append('FEM reference, 48 frames: ' + ', '.join(
        f'frame/{n} {s / 3600:.2f} h' for n, s in out['fem_reference_trajectory_seconds'].items()))
    for entry in record['xpbd']:
        sps = entry['seconds_per_sweep']
        scan = {f'n{n}_k{k}': frames * n * k * sps for n in SUBSTEPS for k in SWEEPS}
        out['xpbd'][entry['variant']] = {
            'seconds_per_sweep': sps,
            'dynamic_identity_case_max_seconds': dynamic['max_sweeps'] * sps,
            'static_identity_case_max_seconds': static['max_maps'] * static['iterations_per_map'] * sps,
            'scan_cell_seconds': scan, 'scan_grid_total_seconds': sum(scan.values())}
        x = out['xpbd'][entry['variant']]
        out['lines'].append(f"{entry['variant']:18s} {sps:.4f} s/sweep; dynamic case <= {x['dynamic_identity_case_max_seconds'] / 60:.1f} min; "
                            f"static case <= {x['static_identity_case_max_seconds'] / 3600:.1f} h; "
                            f"48-frame grid n{SUBSTEPS} x k{SWEEPS} {x['scan_grid_total_seconds'] / 3600:.2f} h")
    return out


if __name__ == '__main__':
    main()
