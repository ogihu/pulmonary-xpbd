"""Frame-matched GPU XPBD trajectories scored against the saved FEM reference (frame/64).

Every configuration (variant, substeps n, sweeps k, compliance scale c) runs the full
protocol of the reference (0.1 s ramp, then hold) on the GPU, one host round trip per frame,
with the load evaluated at every substep end time as in the reference. Per frame: status,
mass-weighted total / magnitude / shape error, maximum nodal error, minimum Jacobian (safety)
and the per-element Jacobian difference to the FEM frame (accuracy), pressure-surface area
ratio next to the FEM one (not a lumen cross-section), host wall time and CUDA event time.
Per run: trajectory class per the frozen criteria, the trajectory RMS error

    E_traj = sqrt(sum_f |u_f - ref_f|_M^2 / sum_f |ref_f|_M^2),

the same against the FEM with the same substep (a separate comparison, not an additive
decomposition of solver and time errors), and the static residual of the final hold state under the original
material (c = 1). frame/32 vs frame/64 is a sensitivity indicator, not an error bound.
c rescales the XPBD compliance, so it changes the stiffness of the computed model: calibration
compensates the total numerical bias of a limited budget to approximate the original FEM
response; it does not solve the original equations more accurately and is not a tissue stiffness.

    python -B -m calib_xpbd.run_gpu_trajectory --patient 9 --substeps 32 64 --sweeps 1 2 4 8
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import time
from datetime import datetime, timezone

import numpy as np

from . import RESULT_ROOT
from .contract import CONTRACT, code_digest
from .fem_p1 import P1FEM
from .gates import CRITERIA, TRAJECTORY_CLASS, VARIANTS, classify_trajectory, criteria_digest, require_frozen
from .gpu import GPUXPBD
from .guard import memory_bytes, require_idle
from .mesh import load_patient, tube
from .metrics import error_decomposition, jacobians, pressure_surface_area_ratio
from .runtime_storage import atomic_json
from .run_fem_reference import reference_path
from .trajectory import ramp_hold
from .xpbd_stvk import XPBD
from .record_integrity import file_sha256
from .runtime_storage import ProcessLock
from .gpu_launch_policy import MODES, validate_launch, launch_record


def frame_pressures(load, frame: int, frame_dt: float, substeps: int) -> np.ndarray:
    return np.array([load(frame * frame_dt + (s + 1) * frame_dt / substeps) for s in range(substeps)])


def weights_of(mesh, mass):
    return np.where(mesh.fixed, 0., mass)


def squared_norm(x, weights) -> float:
    return float(np.sum(weights[:, None] * np.asarray(x).reshape(-1, 3) ** 2))


def trajectory_rms(states, references, weights) -> float:
    num = sum(squared_norm(u - r, weights) for u, r in zip(states, references))
    den = sum(squared_norm(r, weights) for r in references[:len(states)])
    return float(np.sqrt(num / den))


def load_reference(mesh_name, young, pressure_mmhg, ramp_s, frames):
    from .verify_reference import verify
    patient = 0 if mesh_name == 'tube' else int(mesh_name.removeprefix('patient_'))
    base, checks = verify(patient, young, pressure_mmhg, ramp_s, frames)
    failed = [key for key, value in checks.items() if not value['ok']]
    if failed or base != reference_path(mesh_name, young, pressure_mmhg, ramp_s, frames):
        raise ValueError(f'Reference rejected for {mesh_name}: {failed}')
    record = json.loads((base / 'reference.json').read_text(encoding='utf-8'))
    files = {n: base / f'frames_n{n}.npy' for n in (64, 32)}
    return base, record, {n: np.load(p) for n, p in files.items()}, \
        {f'frames_n{n}.npy': file_sha256(p) for n, p in files.items()}


class ReferenceData:
    """FEM frame/64 states with their per-frame Jacobians and pressure-surface area ratios (computed once),
    coarser same-load FEM trajectories (frame/n) for the solver-vs-time-step split, and the original
    material (c = 1) FEM for the static residual of hold-frame states."""

    def __init__(self, mesh, refs, fem=None, final_pressure=None):
        self.frames = refs[64]
        self.same_step = dict(refs)
        self.jacobians = [jacobians(mesh, r) for r in self.frames]
        self.area = [pressure_surface_area_ratio(mesh, r) for r in self.frames]
        self.fem, self.final_pressure = fem, final_pressure
        self.final_residual = fem.residual(self.frames[-1], final_pressure)[1] if fem is not None else None

    def __len__(self):
        return len(self.frames)

    def __getitem__(self, f):
        return self.frames[f]


def concurrent_cpu_jobs():
    """FEM reference runs alive on this machine (recorded next to GPU timings); None if unknown."""
    command = ("Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | ForEach-Object { $_.CommandLine }")
    try:
        out = subprocess.run(['powershell', '-NoProfile', '-Command', command], capture_output=True, timeout=30)
    except Exception:
        return None
    if out.returncode != 0 or out.stderr.strip():
        return None
    text = out.stdout.decode('utf-8', errors='replace')
    return sorted(set(re.findall(r'calib_xpbd\.(run_fem_reference[^\r\n"]*)', text)))


def run_config(mesh, young, variant, substeps, sweeps, scale, dtype, load, frames, reference: ReferenceData, weights,
               hold_from, max_seconds, diagnostic_path=None, color_order="fixed_start", save_frame_predictors=False, status_read_mode="sweep", launch_mode="legacy"):
    if save_frame_predictors and diagnostic_path is None:
        raise ValueError("save_frame_predictors requires diagnostic_path")
    validate_launch(launch_mode, mesh, young, variant, substeps, sweeps, scale, dtype,
                    color_order, status_read_mode, frames, hold_from, load)
    launch_evidence = launch_record(launch_mode, status_read_mode)
    predictors = []
    frame_dt = CONTRACT.frame_dt_s
    cpu = XPBD(mesh, young, 'stvk', variant['projector'], update=variant['update'], zeta=variant.get('zeta', 0.5),
               compliance_scale=scale, color_order=color_order)
    concurrent = concurrent_cpu_jobs()
    gpu_class = GPUXPBD
    if status_read_mode == 'substep':
        if not (variant['name']=='standard_block' and dtype=='float32' and color_order=='fixed_start'
                and substeps==64 and sweeps==8 and scale==1.0 and mesh.name in ['patient_13', 'patient_60']):
            raise ValueError('substep status reads qualified only for standard_block float32 fixed_start n64 k8 c1')
        from .gpu_status_batch import GPUXPBD as gpu_class
    elif status_read_mode != 'sweep':
        raise ValueError('status_read_mode must be sweep or substep')
    if launch_mode == 'cached':
        from .gpu_cached_launch import GPUXPBD as gpu_class
    gpu = gpu_class(cpu, dtype)
    u = v = np.zeros_like(mesh.rest)
    states, per_frame, status, total_sweeps, seconds, event_seconds = [], [], 'ok', 0, 0., 0.
    try:
        for f in range(frames):
            u, v, info = gpu.step(u, v, frame_pressures(load, f, frame_dt, substeps), frame_dt, sweeps, substeps)
            total_sweeps += info['sweeps']
            seconds += info['wall_seconds']
            event_seconds += info['gpu_event_seconds']
            if info['status'] != 'ok':
                status = info['status']
                per_frame.append({'frame': f + 1, 'status': status, 'failed_at_sweep': info['failed_at_sweep']})
                break
            j = jacobians(mesh, u)
            e = error_decomposition(u, reference[f], mesh, weights)
            area = pressure_surface_area_ratio(mesh, u)
            dj = np.abs(j - reference.jacobians[f])
            per_frame.append({'frame': f + 1, 'status': 'ok', 'relative_total': e['relative_total'],
                              'magnitude_ratio': e['magnitude_ratio'], 'relative_shape_error': e['relative_shape_error'],
                              'max_node_error_over_rms_reference': e['max_node_error_over_rms_reference'],
                              'minimum_jacobian': float(j.min()), 'inverted_tets': int((j <= 0).sum()),
                              'reference_minimum_jacobian': float(reference.jacobians[f].min()),
                              'jacobian_max_abs_error': float(dj.max()),
                              'jacobian_rms_error': float(np.sqrt(np.mean(dj ** 2))),
                              'max_displacement_m': float(np.linalg.norm(u, axis=1).max()),
                              'pressure_surface_area_ratio': area,
                              'reference_pressure_surface_area_ratio': reference.area[f],
                              'gpu_seconds': info['wall_seconds'], 'gpu_event_seconds': info['gpu_event_seconds']})
            states.append(u.copy())
            if save_frame_predictors:
                predictors.append(gpu._read(gpu.pred, (gpu.n, 3)).copy())
            if j.min() <= 0:
                status = 'inversion'
                break
            if seconds > max_seconds:
                status = 'time_exhausted'
                break
        memory = gpu.device_memory()
        if diagnostic_path is not None and status == 'ok' and len(states) == frames:
            predictor = gpu._read(gpu.pred, (gpu.n, 3)).astype(np.float64)
            from pathlib import Path
            path = Path(diagnostic_path)
            path.parent.mkdir(parents=True, exist_ok=True)
            # Diagnostic export is outside the measured gpu.step intervals.
            from .runtime_storage import atomic_npz
            atomic_npz(path, states=np.asarray(states), final_velocity=v, final_predictor=predictor,
                     substep_dt=frame_dt / substeps, final_pressure=reference.final_pressure,
                     node_rest=mesh.rest, pressure_faces=mesh.faces, color_order=cpu.color_order,
                     launch_mode=launch_mode, launch_provenance_json=json.dumps(launch_evidence, sort_keys=True),
                     **({"frame_predictors": np.asarray(predictors)} if save_frame_predictors else {}))
    finally:
        gpu.close()
    ok = [p for p in per_frame if p['status'] == 'ok']
    max_error = max((p['relative_total'] for p in ok), default=None)
    complete = status == 'ok' and len(states) == frames
    same_step = reference.same_step.get(substeps)
    residual = reference.fem.residual(states[-1], reference.final_pressure)[1] \
        if complete and reference.fem is not None else None
    verdict = classify_trajectory(status, [p['minimum_jacobian'] for p in ok],
                                  [p['max_displacement_m'] for p in ok], hold_from, max_error)
    run = {'launch_mode': launch_mode, 'launch_provenance': launch_evidence,
           'status_read_mode': status_read_mode, 'color_order': cpu.color_order, 'variant': variant['name'], 'substeps': substeps, 'sweeps_per_substep': sweeps, 'compliance_scale': scale,
           'dtype': dtype, 'status': status, 'trajectory_status': verdict,
           'trajectory_class': TRAJECTORY_CLASS[verdict], 'frames_completed': len(states), 'complete': complete,
           'sweeps': total_sweeps, 'gpu_seconds': seconds, 'gpu_seconds_per_sweep': seconds / max(total_sweeps, 1),
           'gpu_event_seconds': event_seconds,
           'timing_scope': {'gpu_seconds': 'host wall time of every frame call: uploads, kernels, per-sweep status '
                                           'reads (safety check), downloads' if status_read_mode=='sweep' else 'host wall time of frame calls: uploads, kernels, device sweep safety checks, substep status reads, downloads',
                            'gpu_event_seconds': 'CUDA event interval on the default stream from the first kernel '
                                                 'to the last of each frame call; includes device idle gaps while '
                                                 'the host launches kernels and reads the status'},
           'concurrent_cpu_jobs_at_start': concurrent,
           'counts': cpu.counts(total_sweeps, len(states) * substeps),
           'trajectory_rms_error': trajectory_rms(states, reference, weights) if states else None,
           'trajectory_rms_error_vs_same_step_fem': trajectory_rms(states, list(same_step), weights)
           if states and same_step is not None else None,
           'final_original_material_static_residual': residual,
           'reference_final_original_material_static_residual': reference.final_residual,
           'max_relative_error': max_error,
           'final': ok[-1] if complete else None,
           'ramp_max_relative_error': max((p['relative_total'] for p in ok if p['frame'] <= hold_from), default=None),
           'hold_max_relative_error': max((p['relative_total'] for p in ok if p['frame'] > hold_from), default=None),
           'per_frame': per_frame, 'device_memory': memory}
    if diagnostic_path is not None and complete:
        run["state_export"] = {"file": str(diagnostic_path), "sha256": file_sha256(path)}
    from .report_validation import run_validity
    run['report_validity'] = run_validity(run, frames)
    run['concurrent_cpu_jobs_at_end'] = concurrent_cpu_jobs()
    run['competition_observation_scope'] = 'Known jobs at endpoints only; not continuous GPU exclusivity verification'
    run['diagnostics'] = {'frame_predictors_saved': bool(save_frame_predictors and complete and diagnostic_path is not None), 'scope': 'last substep of each output frame', 'outside_gpu_call_timer': True}
    return run


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--patient', type=int, default=9, help='0 = test tube')
    parser.add_argument('--frames', type=int, default=48)
    parser.add_argument('--ramp-s', type=float, default=0.1)
    parser.add_argument('--young-kpa', type=float, default=206)
    parser.add_argument('--pressure-mmhg', type=float, default=10)
    parser.add_argument('--variants', nargs='+', default=[v['name'] for v in VARIANTS])
    parser.add_argument('--substeps', type=int, nargs='+', default=[32, 64])
    parser.add_argument('--sweeps', type=int, nargs='+', default=[1, 2, 4, 8])
    parser.add_argument('--compliance-scales', type=float, nargs='+', default=[1.0])
    parser.add_argument('--dtype', default='float32', choices=['float32', 'float64'])
    parser.add_argument('--max-seconds', type=float, default=600.)
    parser.add_argument('--export-states', action='store_true', help='Save completed trajectories next to the report.')
    parser.add_argument('--color-order', choices=('fixed_start', 'alternate_start'), default='fixed_start')
    parser.add_argument('--status-read-mode', choices=('sweep','substep'), default='sweep')
    parser.add_argument('--launch-mode', choices=MODES, default='legacy',
                        help='Opt-in host launch optimization; cached accepts qualified conditions only.')
    parser.add_argument('--label', default='baseline')
    parser.add_argument('--save-frame-predictors', action='store_true', help='Export all final-substep predictors; implies --export-states.')
    args = parser.parse_args()
    if args.save_frame_predictors:
        args.export_states = True
    # Reject an incompatible requested grid before GPU initialization or partial output.
    names = {v['name']: v for v in VARIANTS}
    from types import SimpleNamespace
    requested_load = ramp_hold(CONTRACT.pressure_pa(args.pressure_mmhg), args.ramp_s)
    for name in args.variants:
        if name not in names:
            parser.error(f'Unknown variant: {name}')
        for n in args.substeps:
            for k in args.sweeps:
                for scale in args.compliance_scales:
                    try:
                        validate_launch(args.launch_mode, SimpleNamespace(name=f'patient_{args.patient:02d}'),
                                        args.young_kpa, names[name], n, k, scale, args.dtype,
                                        args.color_order, args.status_read_mode, args.frames,
                                        int(round(args.ramp_s / CONTRACT.frame_dt_s)), requested_load)
                    except ValueError as exc:
                        parser.error(str(exc))
    frozen = require_frozen()
    require_idle()
    mesh = tube() if args.patient == 0 else load_patient(args.patient)
    base, ref_record, refs, ref_hashes = load_reference(mesh.name, args.young_kpa, args.pressure_mmhg, args.ramp_s,
                                                        args.frames)
    weights = weights_of(mesh, mesh.lumped_mass(CONTRACT.density_kg_m3))
    hold_from = int(round(args.ramp_s / CONTRACT.frame_dt_s))
    load = ramp_hold(CONTRACT.pressure_pa(args.pressure_mmhg), args.ramp_s)
    reference = ReferenceData(mesh, refs, P1FEM(mesh, args.young_kpa, 'stvk'), load(args.frames * CONTRACT.frame_dt_s))
    names = {v['name']: v for v in VARIANTS}
    out = RESULT_ROOT / 'gpu_trajectory'
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{args.label}_{mesh.name}_{datetime.now().strftime('%Y%m%dT%H%M%S')}.json"
    sensitivity_rms = trajectory_rms(list(refs[32]), refs[64], weights)
    record = {'launch_mode': args.launch_mode, 'launch_provenance': launch_record(args.launch_mode, args.status_read_mode),
              'label': args.label, 'mesh': mesh.summary(), 'young_kpa': args.young_kpa,
              'pressure_mmhg': args.pressure_mmhg, 'ramp_s': args.ramp_s, 'frames': args.frames,
              'hold_from_frame': hold_from, 'color_order': args.color_order, 'dtype': args.dtype, 'reference': base.name,
              'reference_sha256': ref_hashes, 'reference_sensitivity_trajectory_rms': sensitivity_rms,
              'reference_sensitivity_per_frame': ref_record['sensitivity_32_vs_64_per_frame'],
              'criteria_version': CRITERIA['version'], 'criteria_digest': criteria_digest(),
              'criteria_frozen_utc': frozen['frozen_utc'], 'contract_digest': CONTRACT.digest(),
              'code_digest': code_digest(), 'started_utc': datetime.now(timezone.utc).isoformat(),
              'reference_final_original_material_static_residual': reference.final_residual,
              'note': 'compliance_scale is a numerical calibration factor, not a tissue stiffness', 'runs': []}
    from .execution_evidence import environment_record
    record['execution_environment'] = environment_record()
    print(f'reference sensitivity E_traj(32 vs 64) = {sensitivity_rms:.3e}', flush=True)
    start = time.perf_counter()
    for scale in args.compliance_scales:
        for n in args.substeps:
            for k in args.sweeps:
                for name in args.variants:
                    state_path = path.with_name(f"{path.stem}_run{len(record['runs'])}.npz") if args.export_states else None
                    run = run_config(mesh, args.young_kpa, names[name], n, k, scale, args.dtype, load, args.frames,
                                     reference, weights, hold_from, args.max_seconds, diagnostic_path=state_path,
                                     color_order=args.color_order, status_read_mode=args.status_read_mode,
                                     launch_mode=args.launch_mode,
                                     save_frame_predictors=args.save_frame_predictors)
                    run['error_exceeds_reference_sensitivity'] = (run['trajectory_rms_error'] is not None
                                                                  and run['trajectory_rms_error'] > sensitivity_rms)
                    record['runs'].append(run)
                    atomic_json(path, record)
                    err = run['trajectory_rms_error']
                    print(f"c={scale:<6g} n={n:<3d} k={k:<2d} {name:18s} {run['trajectory_status']:20s} "
                          f"{run['frames_completed']:2d}/{args.frames} E_traj {err if err is not None else float('nan'):.3e} "
                          f"max {run['max_relative_error'] or float('nan'):.3e} gpu {run['gpu_seconds']:.1f}s", flush=True)
    record.update(host_memory=memory_bytes(), wall_seconds=time.perf_counter() - start,
                  finished_utc=datetime.now(timezone.utc).isoformat())
    atomic_json(path, record)
    print(path)


if __name__ == '__main__':
    with ProcessLock(RESULT_ROOT / 'locks' / 'gpu.lock'):
        main()
