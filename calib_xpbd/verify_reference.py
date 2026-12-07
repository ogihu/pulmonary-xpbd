"""Read-only completeness and condition check of a saved FEM reference before it is used.

Checks the finished mark together with: no live writer or leftover checkpoint, the same
physics contract and FEM-relevant code (checkpoint signature recomputed now), the expected
patient mesh, load and frame parameters, arrays present with the expected shape and finite,
static and dynamic solver residuals recorded, finite and below the limit (static minimum J > 0),
and a full-length finite 32-vs-64 sensitivity.
The residual limit is an operational completeness gate, not a paper accuracy criterion.

    python -B -m calib_xpbd.verify_reference --patient 9
Exit code 0 = usable, 1 = not usable. A record is written to RESULT_ROOT/chain_logs.
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone

import numpy as np

from . import RESULT_ROOT
from .contract import CONTRACT
from .guard import pid_alive
from .mesh import load_patient, tube
from .run_fem_reference import reference_path, signature

RESIDUAL_LIMIT = 1e-6


def verify(patient, young=206., pressure_mmhg=10., ramp_s=0.1, frames=48):
    mesh = tube() if patient == 0 else load_patient(patient)
    base = reference_path(mesh.name, young, pressure_mmhg, ramp_s, frames)
    checks = {}

    def check(name, ok, detail=None):
        checks[name] = {'ok': bool(ok), 'detail': detail}
        return ok

    path = base / 'reference.json'
    if not check('reference_json', path.exists(), str(path)):
        return base, checks
    record = json.loads(path.read_text(encoding='utf-8'))
    check('finished_utc', 'finished_utc' in record, record.get('finished_utc'))
    lock = base / 'running.lock'
    owner = json.loads(lock.read_text(encoding='utf-8')).get('pid') if lock.exists() else None
    check('no_live_writer', owner is None or not pid_alive(owner), owner)
    leftovers = sorted(p.name for p in base.glob('checkpoint_n*.npz*'))
    check('no_leftover_checkpoint', not leftovers, leftovers)
    params = {'mesh': mesh.name, 'young_kpa': young, 'pressure_mmhg': pressure_mmhg,
              'ramp_s': ramp_s, 'frames': frames, 'frame_dt_s': CONTRACT.frame_dt_s}
    recorded = dict(record)
    summary = record.get('mesh')
    if isinstance(summary, dict):
        recorded['mesh'] = summary.get('name')
        check('mesh_size', summary.get('nodes') == len(mesh.rest) and summary.get('tets') == len(mesh.tets),
              summary)
    check('parameters', all(recorded.get(k) == v for k, v in params.items()),
          {k: [recorded.get(k), v] for k, v in params.items()})
    check('contract_digest', record.get('contract_digest') == CONTRACT.digest())
    check('code_signature', record.get('checkpoint_signature') == signature({k: recorded.get(k) for k in params}),
          'recorded parameters (numeric match checked above; int/float as recorded) + contract + '
          'FEM-relevant source hashes, recomputed now')
    static_path = base / 'static.npy'
    if check('static_present', static_path.exists()):
        static = np.load(static_path)
        check('static_shape_finite', static.shape == mesh.rest.shape and np.isfinite(static).all(), static.shape)
    static_info = record.get('static', {})
    static_residual = static_info.get('relative_residual')
    check('static_solver', static_residual is not None and np.isfinite(static_residual)
          and static_residual <= RESIDUAL_LIMIT and static_info.get('minimum_jacobian', 0) > 0,
          {k: static_info.get(k) for k in ('relative_residual', 'minimum_jacobian', 'roundoff_limited')})
    for n in (64, 32):
        frames_path = base / f'frames_n{n}.npy'
        if not check(f'frames_n{n}_present', frames_path.exists()):
            continue
        states = np.load(frames_path, mmap_mode='r')
        check(f'frames_n{n}_shape', states.shape == (frames, *mesh.rest.shape), states.shape)
        check(f'frames_n{n}_finite', bool(np.isfinite(states).all()))
        check(f'frames_n{n}_nonzero_final', float(np.abs(states[-1]).max()) > 0)
        run = record.get('runs', {}).get(str(n), {})
        residual = run.get('worst_relative_residual')
        check(f'run_n{n}_residual', residual is not None and np.isfinite(residual) and residual <= RESIDUAL_LIMIT,
              residual)
        check(f'run_n{n}_diagnostics', len(run.get('frame_diagnostics', [])) == frames,
              len(run.get('frame_diagnostics', [])))
    sensitivity = record.get('sensitivity_32_vs_64_per_frame', [])
    check('sensitivity', len(sensitivity) == frames and bool(np.isfinite(sensitivity).all()),
          {'frames': len(sensitivity), 'max': max(sensitivity) if sensitivity else None,
           'final': sensitivity[-1] if sensitivity else None})
    return base, checks


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--patient', type=int, required=True, help='0 = test tube')
    parser.add_argument('--frames', type=int, default=48)
    args = parser.parse_args()
    base, checks = verify(args.patient, frames=args.frames)
    usable = bool(checks) and all(c['ok'] for c in checks.values()) and 'finished_utc' in checks
    out = RESULT_ROOT / 'chain_logs'
    out.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S')
    record = {'reference': str(base), 'usable': usable, 'residual_limit': RESIDUAL_LIMIT,
              'residual_limit_meaning': 'operational completeness gate, not a paper accuracy criterion',
              'checks': checks, 'checked_utc': datetime.now(timezone.utc).isoformat()}
    (out / f'verify_{base.name}_{stamp}.json').write_text(json.dumps(record, indent=2, default=float),
                                                          encoding='utf-8')
    for name, c in checks.items():
        print(f"{'ok  ' if c['ok'] else 'FAIL'} {name} {c['detail'] if not c['ok'] else ''}")
    print('usable' if usable else 'NOT usable', base)
    raise SystemExit(0 if usable else 1)


if __name__ == '__main__':
    main()
