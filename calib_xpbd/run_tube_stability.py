"""Small frame-matched stability scan on the test tube (light; minutes on one core).

Same 1/240 s frames and the same continuous load history for every cell. Factors are
separated: XPBD variant, pressure update (per iteration / per substep), load ramp
(instant / 0.1 s), substeps {1,2,4,8,16,32}, sweeps {1,4,16}, and tube configuration
(wall thickness, modulus). The FEM reference uses frame/32 steps; FEM with the frame
step is reported to show the time-discretisation gap. E*dt^2/(rho*h^2) is recorded as a
diagnostic only, not as a stability criterion. Element quality and the inertial predictor
are not varied here.

    python -B -m calib_xpbd.run_tube_stability
"""
from __future__ import annotations

import itertools
import json
from datetime import datetime, timezone

import numpy as np

from . import RESULT_ROOT
from .contract import CONTRACT, code_digest
from .fem_p1 import P1FEM
from .mesh import tube
from .metrics import error_decomposition, jacobians
from .trajectory import fem_frames, ramp_hold, xpbd_frames
from .xpbd_stvk import XPBD

FRAMES = 48
SUBSTEPS = (1, 2, 4, 8, 16, 32)
SWEEPS = (1, 4, 16)
RAMPS_S = (0.0, 0.1)
CONFIGS = ({'thickness_m': 0.0016, 'young_kpa': 206}, {'thickness_m': 0.0032, 'young_kpa': 206},
           {'thickness_m': 0.0016, 'young_kpa': 1640})
SHORT = {'nonfinite': 'NF', 'linear_block_failure': 'BF', 'displacement_bound': 'DB', 'inversion': 'INV',
         'time_exhausted': 'TO'}


def trajectory_error(states, reference, mesh, mass):
    totals = [error_decomposition(u, r, mesh, mass) for u, r in zip(states, reference)]
    final = totals[-1]
    return {'final_total': final['relative_total'], 'final_magnitude': final['relative_magnitude_error'],
            'final_magnitude_ratio': final['magnitude_ratio'], 'final_shape': final['relative_shape_error'],
            'max_total_over_frames': max(t['relative_total'] for t in totals)}


def main():
    frame = CONTRACT.frame_dt_s
    pressure = CONTRACT.pressure_pa(10)
    out = RESULT_ROOT / 'r1_tube_stability'
    out.mkdir(parents=True, exist_ok=True)
    result = {'purpose': 'tube stability scan before patient runs', 'frames': FRAMES, 'frame_dt_s': frame,
              'pressure_mmhg': 10, 'contract_digest': CONTRACT.digest(), 'code_digest': code_digest(),
              'started_utc': datetime.now(timezone.utc).isoformat(), 'configs': []}
    for config in CONFIGS:
        mesh = tube(thickness=config['thickness_m'])
        fem = P1FEM(mesh, config['young_kpa'], 'stvk')
        entry = {**config, 'mesh': mesh.summary(), 'references': {}, 'cells': []}
        references = {}
        for ramp in RAMPS_S:
            load = ramp_hold(pressure, ramp)
            fine, fine_info = fem_frames(fem, load, frame, FRAMES, 32)
            coarse, coarse_info = fem_frames(fem, load, frame, FRAMES, 1)
            references[ramp] = fine
            entry['references'][str(ramp)] = {'fine': fine_info, 'coarse': coarse_info,
                                              'coarse_vs_fine': trajectory_error(coarse, fine, mesh, fem.mass),
                                              'fine_final_max_displacement_m': float(np.linalg.norm(fine[-1], axis=1).max())}
        h = config['thickness_m']
        for consistent, update, ramp, substeps, sweeps in itertools.product(
                (False, True), ('iteration', 'step'), RAMPS_S, SUBSTEPS, SWEEPS):
            solver = XPBD(mesh, config['young_kpa'], 'stvk', 'block', consistent=consistent, pressure_update=update)
            states, counts = xpbd_frames(solver, ramp_hold(pressure, ramp), frame, FRAMES, sweeps, substeps,
                                         max_seconds=120)
            sub = frame / substeps
            cell = {'consistent': consistent, 'pressure_update': update, 'ramp_s': ramp, 'substeps': substeps,
                    'sweeps_per_substep': sweeps, 'status': counts['status'], 'counts': counts,
                    'stiffness_number': config['young_kpa'] * 1000 * sub**2 / (CONTRACT.density_kg_m3 * h**2)}
            if states:
                jmin = min(float(jacobians(mesh, u).min()) for u in states)
                cell['minimum_jacobian_over_frames'] = jmin
                if counts['status'] == 'ok' and jmin <= 0:
                    cell['status'] = 'inversion'
                if len(states) == FRAMES:
                    cell.update(trajectory_error(states, references[ramp], mesh, fem.mass))
            entry['cells'].append(cell)
        result['configs'].append(entry)
        path = out / 'tube_stability.json'
        path.write_text(json.dumps(result, indent=2, default=float), encoding='utf-8')
        print_table(entry)
    result['finished_utc'] = datetime.now(timezone.utc).isoformat()
    path.write_text(json.dumps(result, indent=2, default=float), encoding='utf-8')
    print(path)


def print_table(entry):
    print(f"\n=== tube h={entry['thickness_m'] * 1000:.1f} mm, E={entry['young_kpa']} kPa ===")
    for ramp, ref in entry['references'].items():
        print(f"  FEM frame-step vs frame/32 (ramp {ramp}s): final {ref['coarse_vs_fine']['final_total']:.2%}")
    groups = {}
    for c in entry['cells']:
        groups.setdefault((c['consistent'], c['pressure_update'], c['ramp_s']), []).append(c)
    for (consistent, update, ramp), cells in groups.items():
        print(f"  {'consistent' if consistent else 'standard  '} pressure/{update:9s} ramp {ramp}s   "
              + '  '.join(f'k={k:<6d}' for k in SWEEPS))
        for n in SUBSTEPS:
            row = []
            for k in SWEEPS:
                c = next(c for c in cells if c['substeps'] == n and c['sweeps_per_substep'] == k)
                row.append(SHORT.get(c['status'], f"{c['final_total']:.1%}" if 'final_total' in c else '?').ljust(8))
            print(f'    n={n:<3d}' + ' '.join(row))


if __name__ == '__main__':
    main()
