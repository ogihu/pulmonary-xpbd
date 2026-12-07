"""Time-step sensitivity of the FEM reference over a representative transient window.

Implicit-Euler FEM with frame/16, frame/32 and frame/64 steps under the same load history
(default: 0.1 s ramp, first 12 frames = 0.05 s, inside the ramp). Each coarser trajectory
is compared with the finest one at every frame (mass-weighted relative error, unrounded),
so the reference uncertainty can be set against the XPBD errors to be calibrated. The
finest step is itself not exact; the differences bound the step sensitivity only.

    python -B -m calib_xpbd.run_fem_time_sensitivity --patient 9
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone

import numpy as np

from . import RESULT_ROOT
from .contract import CONTRACT, code_digest
from .fem_p1 import P1FEM
from .guard import memory_bytes, require_idle
from .mesh import load_patient, tube
from .metrics import error_decomposition
from .trajectory import fem_frames, ramp_hold


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--patient', type=int, default=9, help='0 = test tube')
    parser.add_argument('--frames', type=int, default=12)
    parser.add_argument('--ramp-s', type=float, default=0.1)
    parser.add_argument('--substeps', type=int, nargs='+', default=[16, 32, 64])
    parser.add_argument('--young-kpa', type=float, default=206)
    parser.add_argument('--pressure-mmhg', type=float, default=10)
    args = parser.parse_args()
    require_idle()
    mesh = tube() if args.patient == 0 else load_patient(args.patient)
    fem = P1FEM(mesh, args.young_kpa, 'stvk')
    load = ramp_hold(CONTRACT.pressure_pa(args.pressure_mmhg), args.ramp_s)
    out = RESULT_ROOT / 'fem_time_sensitivity'
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"fem_dt_{mesh.name}_{datetime.now().strftime('%Y%m%dT%H%M%S')}.json"
    record = {'purpose': 'FEM reference time-step sensitivity over a transient window', 'mesh': mesh.summary(),
              'frames': args.frames, 'frame_dt_s': CONTRACT.frame_dt_s, 'ramp_s': args.ramp_s,
              'young_kpa': args.young_kpa, 'pressure_mmhg': args.pressure_mmhg,
              'contract_digest': CONTRACT.digest(), 'code_digest': code_digest(),
              'started_utc': datetime.now(timezone.utc).isoformat(), 'runs': {}, 'comparisons': {}}
    states = {}
    for n in sorted(args.substeps):
        states[n], info = fem_frames(fem, load, CONTRACT.frame_dt_s, args.frames, n)
        info['memory'] = memory_bytes()
        record['runs'][str(n)] = info
        path.write_text(json.dumps(record, indent=2, default=float), encoding='utf-8')
        print(f"frame/{n}: {info['wall_seconds']:.0f} s, worst residual {info['worst_relative_residual']:.2e}", flush=True)
    finest = max(states)
    for n in sorted(states):
        if n == finest:
            continue
        rows = [error_decomposition(a, b, mesh, fem.mass) for a, b in zip(states[n], states[finest])]
        totals = [r['relative_total'] for r in rows]
        record['comparisons'][f'{n}_vs_{finest}'] = {
            'per_frame_relative_total': totals, 'max': float(np.max(totals)), 'final': float(totals[-1]),
            'per_frame_magnitude_ratio': [r['magnitude_ratio'] for r in rows]}
        print(f"frame/{n} vs frame/{finest}: max {np.max(totals):.3e}, final {totals[-1]:.3e}", flush=True)
    record['finished_utc'] = datetime.now(timezone.utc).isoformat()
    path.write_text(json.dumps(record, indent=2, default=float), encoding='utf-8')
    print(path)


if __name__ == '__main__':
    main()
