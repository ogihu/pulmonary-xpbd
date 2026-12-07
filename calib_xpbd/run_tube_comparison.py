"""Tube: steady-state evidence and frame-matched three-way comparison (light; minutes).

Part A (FEM only): implicit-Euler trajectory with frame/32 steps for 0.5 s, recording kinetic
energy, inertial and damping force ratios, distance to the static FEM solution and the
frame-to-frame change, so the response at 0.2 s can be judged against the static state
instead of being assumed steady. The frame-step FEM gap is stored unrounded.
Part B (XPBD): every variant in gates.VARIANTS, substeps {4, 8, 16, 32}, sweeps {1, 4, 16},
ramps {0, 0.1 s}, three tube configurations; error vs the frame/32 FEM at EVERY frame and
the per-frame residual of each substep's own implicit equation. Wall time, substeps,
pressure evaluations and the dispatch estimate are recorded as cost.
Writes a new timestamped file; the earlier tube_stability.json is left unchanged.

    python -B -m calib_xpbd.run_tube_comparison
"""
from __future__ import annotations

import itertools
import json
from datetime import datetime, timezone

import numpy as np

from . import RESULT_ROOT
from .contract import CONTRACT, code_digest
from .fem_p1 import P1FEM
from .gates import VARIANTS
from .geometry import mesh_diagnostics
from .mesh import tube
from .metrics import error_decomposition, jacobians
from .trajectory import fem_frames, ramp_hold, xpbd_frames
from .xpbd_stvk import XPBD

FRAMES = 48
HOLD_FRAMES = 120
SUBSTEPS = (4, 8, 16, 32)
SWEEPS = (1, 4, 16)
RAMPS_S = (0.0, 0.1)
CONFIGS = ({'thickness_m': 0.0016, 'young_kpa': 206}, {'thickness_m': 0.0032, 'young_kpa': 206},
           {'thickness_m': 0.0016, 'young_kpa': 1640})
SHORT = {'nonfinite': 'NF', 'linear_block_failure': 'BF', 'displacement_bound': 'DB', 'inversion': 'INV',
         'time_exhausted': 'TO'}


def per_frame_errors(states, reference, mesh, mass):
    rows = [error_decomposition(u, r, mesh, mass) for u, r in zip(states, reference)]
    return [{k: row[k] for k in ('relative_total', 'magnitude_ratio', 'relative_magnitude_error',
                                 'relative_shape_error')} for row in rows]


def summary(errors):
    totals = np.array([e['relative_total'] for e in errors])
    return {'final_total': float(totals[-1]), 'max_total_over_frames': float(totals.max()),
            'mean_total_over_frames': float(totals.mean()), 'final_magnitude_ratio': errors[-1]['magnitude_ratio'],
            'final_shape': errors[-1]['relative_shape_error']}


def main():
    frame = CONTRACT.frame_dt_s
    pressure = CONTRACT.pressure_pa(10)
    out = RESULT_ROOT / 'r1_tube_stability'
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"tube_three_way_{datetime.now().strftime('%Y%m%dT%H%M%S')}.json"
    result = {'purpose': 'tube steady-state evidence and three-way frame-matched comparison', 'frames': FRAMES,
              'hold_frames': HOLD_FRAMES, 'frame_dt_s': frame, 'pressure_mmhg': 10, 'variants': VARIANTS,
              'contract_digest': CONTRACT.digest(), 'code_digest': code_digest(),
              'started_utc': datetime.now(timezone.utc).isoformat(), 'configs': []}
    for config in CONFIGS:
        mesh = tube(thickness=config['thickness_m'])
        fem = P1FEM(mesh, config['young_kpa'], 'stvk')
        static, static_info = fem.static(pressure)
        entry = {**config, 'mesh': mesh.summary(), 'fem_static': static_info,
                 'geometry': mesh_diagnostics(mesh, frame, SUBSTEPS, pressure, config['young_kpa'] * 1e3,
                                              CONTRACT.density_kg_m3),
                 'references': {}, 'cells': []}
        references = {}
        for ramp in RAMPS_S:
            load = ramp_hold(pressure, ramp)
            fine, fine_info = fem_frames(fem, load, frame, HOLD_FRAMES, 32, static_state=static, static_pressure=pressure)
            coarse, coarse_info = fem_frames(fem, load, frame, FRAMES, 1, static_state=static, static_pressure=pressure)
            references[ramp] = fine[:FRAMES]
            gap = per_frame_errors(coarse, fine[:FRAMES], mesh, fem.mass)
            entry['references'][str(ramp)] = {
                'fine': fine_info, 'coarse': coarse_info, 'coarse_vs_fine_per_frame': gap,
                'coarse_vs_fine': summary(gap),
                'fine_at_0p2s_vs_0p5s': error_decomposition(fine[FRAMES - 1], fine[-1], mesh, fem.mass)['relative_total'],
                'fine_final_max_displacement_m': float(np.linalg.norm(fine[FRAMES - 1], axis=1).max())}
        for variant, ramp, substeps, sweeps in itertools.product(VARIANTS, RAMPS_S, SUBSTEPS, SWEEPS):
            solver = XPBD(mesh, config['young_kpa'], 'stvk', variant['projector'], update=variant['update'],
                          zeta=variant.get('zeta', 0.5))
            states, counts = xpbd_frames(solver, ramp_hold(pressure, ramp), frame, FRAMES, sweeps, substeps,
                                         max_seconds=120, fem=fem, static_state=static, static_pressure=pressure)
            cell = {'variant': variant['name'], 'ramp_s': ramp, 'substeps': substeps, 'sweeps_per_substep': sweeps,
                    'dt_sub_s': frame / substeps, 'status': counts['status'], 'counts': counts}
            if states:
                jmin = min(float(jacobians(mesh, u).min()) for u in states)
                cell['minimum_jacobian_over_frames'] = jmin
                if counts['status'] == 'ok' and jmin <= 0:
                    cell['status'] = 'inversion'
                if len(states) == FRAMES:
                    errors = per_frame_errors(states, references[ramp], mesh, fem.mass)
                    cell['per_frame_errors'] = errors
                    cell.update(summary(errors))
            entry['cells'].append(cell)
        result['configs'].append(entry)
        path.write_text(json.dumps(result, indent=2, default=float), encoding='utf-8')
        print_tables(entry)
    result['finished_utc'] = datetime.now(timezone.utc).isoformat()
    path.write_text(json.dumps(result, indent=2, default=float), encoding='utf-8')
    print(path)


def print_tables(entry):
    print(f"\n=== tube h={entry['thickness_m'] * 1000:.1f} mm, E={entry['young_kpa']} kPa ===")
    for ramp, ref in entry['references'].items():
        d = ref['fine']['frame_diagnostics']
        at = d[FRAMES - 1]
        print(f"  ramp {ramp}s: frame-step FEM vs frame/32 final {ref['coarse_vs_fine']['final_total']:.3e} "
              f"(max {ref['coarse_vs_fine']['max_total_over_frames']:.3e}); 0.2s vs 0.5s {ref['fine_at_0p2s_vs_0p5s']:.3e}; "
              f"at 0.2s KE {at['kinetic_energy_j']:.3e} J, inertial {at['inertial_force_ratio']:.3e}, "
              f"damping {at['damping_force_ratio']:.3e}, static diff {at.get('static_difference', float('nan')):.3e}, "
              f"frame change {at['frame_change']:.3e}")
    for variant, ramp in itertools.product(VARIANTS, RAMPS_S):
        cells = [c for c in entry['cells'] if c['variant'] == variant['name'] and c['ramp_s'] == ramp]
        print(f"  {variant['name']:18s} ramp {ramp}s  final total error / max over frames / last step residual")
        for n in SUBSTEPS:
            row = []
            for k in SWEEPS:
                c = next(c for c in cells if c['substeps'] == n and c['sweeps_per_substep'] == k)
                if 'final_total' in c:
                    residual = c['counts']['frame_diagnostics'][-1].get('step_residual', float('nan'))
                    row.append(f"{c['final_total']:.3e}/{c['max_total_over_frames']:.3e}/{residual:.1e}")
                else:
                    row.append(SHORT.get(c['status'], c['status']))
            print(f'    n={n:<3d} ' + '  '.join(f'k={k}: {r:<30s}' for k, r in zip(SWEEPS, row)))


if __name__ == '__main__':
    main()
