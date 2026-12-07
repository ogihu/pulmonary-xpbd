"""Pre-registered R1 gate: criteria, budgets, failure classes and verdicts.

CRITERIA is frozen with `freeze()` before any patient gate run; patient runs call
`require_frozen()`, which refuses to start unless the frozen digest equals the current one.
Any later change needs a new version and a CRITERIA_HISTORY entry; frozen files are never
overwritten. Verdicts: pass | fail (converged, wrong answer) | invalid (unstable or
geometrically invalid) | inconclusive (stagnated or budget/time exhausted). Completing the
sweep budget is never evidence of convergence.
"""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone

from . import RESULT_ROOT

FREEZE_DIR = RESULT_ROOT / 'criteria_freeze'

VARIANTS = (
    {'name': 'standard_block', 'update': 'standard', 'projector': 'block', 'role': 'main comparator'},
    {'name': 'standard_scalar', 'update': 'standard', 'projector': 'scalar', 'role': 'main comparator (row form)'},
    {'name': 'bpxpbd_scalar', 'update': 'bpxpbd', 'projector': 'scalar', 'zeta': 0.5,
     'role': 'prior-work comparator (Chen et al. B-PXPBD, paper default zeta)'},
    {'name': 'consistent_scalar', 'update': 'consistent', 'projector': 'scalar', 'role': 'diagnostic'},
    {'name': 'consistent_block', 'update': 'consistent', 'projector': 'block', 'role': 'diagnostic, R1 gating'},
)

CRITERIA_HISTORY = (
    {'date': '2026-11-03', 'version': 'R1-2026-11-03', 'kind': 'initial',
     'change': 'Gate criteria, failure classes and budgets written before any patient run.'},
    {'date': '2026-11-03', 'version': 'R1-2026-11-03', 'kind': 'tube development revision (post hoc)',
     'change': 'Quasi-static fixed point: convergence changed from map change alone to FEM static residual '
               'AND map change, after a tube run in which the change test passed while the FEM static residual '
               'plateaued at 1.19e-9 (displacement error 9e-12). The unit-test residual tolerance was set to 1e-8 '
               'after seeing that plateau. Gate value fem_static_residual_max = 1e-7 unchanged. Decided after '
               'observing results, on the tube only.'},
    {'date': '2026-11-04', 'version': 'R1-2026-11-04', 'kind': 'scope revision (no threshold changed)',
     'change': 'Added B-PXPBD (scalar rows, zeta 0.5 fixed) as prior-work comparator and scalar variants of '
               'standard/consistent for a same-projector comparison; consistent_block stays the gating variant. '
               'Patient frame-matched substep candidates {8, 16, 32}. Per-case time budgets to be set from the '
               'patient 9 time/memory probe before freezing.'},
    {'date': '2026-11-04', 'version': 'R1-2026-11-04b', 'kind': 'scope revision after patient 9 probe (post hoc)',
     'change': 'Static XPBD identity deferred (not evaluated): 10.7-24.7 h per variant and map_dt 1/2400 lies in '
               'the step range where patient 9 failed. Not replaced by the FEM dynamic-to-static check, which is '
               'reported separately and does not verify XPBD statics. Trajectory classes split into validity '
               'failure / response divergence / accuracy failure / nonconvergence; the accuracy threshold (max '
               'relative error over frames > 1.0) and the divergence rule were set after seeing tube results. '
               'Patient substeps: 8 recorded as failed, 32 primary, 16 limited to standard and B-PXPBD, 64 as '
               'step sensitivity. Main runs on GPU FP32 after FP64/FP32 parity on patient 9. Reference: FEM '
               'frame/64 with per-frame sensitivity |u_32 - u_64| (patient 9 ramp: 1.8e-2 at frame 1, about 5e-3 '
               'at frames 8-12), set after that measurement.'},
    {'date': '2026-11-04', 'version': 'R1-2026-11-04c', 'kind': 'calibration protocol added before patient 9 '
                                                                 'baseline scoring',
     'change': 'Added the compliance calibration protocol (objective, search, eligibility, comparisons, transfer). '
               'Its shape (trajectory RMS objective, c < 1 search range) was chosen after tube development runs '
               '(smoke_tube_20261104T142651, smoke_scale_tube_20261104T142812); no patient 9 trajectory was scored '
               'against the FEM reference before this entry. No R1 threshold changed.'},
)

CRITERIA = {
    'version': 'R1-2026-11-04c',
    'variants': VARIANTS,
    'zeta_rule': 'B-PXPBD zeta fixed at the paper default 0.5; other values only as separately reported sensitivity',
    'comparison_rule': 'Calibrated XPBD is compared against standard XPBD at its most favourable (substeps, sweeps) '
                       'setting within the same cost budget, selected on calibration patients only.',
    'dynamic_identity': {
        'gating_variant': 'consistent', 'gating_dt_s': 2e-5,
        'diagnostic_dt_s': [1 / 240, 1 / 2400],
        'fem_residual_max': 1e-8, 'displacement_error_max': 1e-6,
        'checkpoints': [1, 4, 16, 64, 256, 1024, 4096], 'max_sweeps': 4096,
        'max_seconds_per_case': 1200,
        'stagnation_ratio': 0.9, 'stagnation_consecutive': 2, 'growth_factor': 10.0,
    },
    'static_identity': {
        'status': 'deferred_not_evaluated',
        'gating_variant': 'consistent', 'map_dt_s': 1 / 2400, 'iterations_per_map': 2048, 'anderson': 5,
        'fem_static_residual_max': 1e-7, 'map_change_max': 1e-9, 'displacement_error_max': 1e-5,
        'max_maps': 200, 'max_seconds': 3600,
    },
    'fem_dynamic_to_static': 'reported only: FEM trajectory vs static FEM at the hold pressure; '
                             'not evidence of XPBD static convergence',
    'trajectory': {
        'substeps': {'failed_recorded': [8], 'primary': [32], 'limited': {'16': ['standard_block', 'standard_scalar',
                                                                                 'bpxpbd_scalar']},
                     'step_sensitivity': [64]},
        'device': 'GPU FP32 main runs; FP64/FP32 CPU parity per patient before use',
        'reference': 'FEM implicit Euler frame/64, same load history; per-frame reference sensitivity = relative '
                     'difference between frame/32 and frame/64 trajectories. An error difference between methods '
                     'smaller than the sensitivity at that frame is reported as not resolved, not as improvement.',
        'accuracy_failure_max_relative_error': 1.0,
        'divergence_hold_frames': 3, 'divergence_growth_factor': 2.0,
        'classes': {'validity_failure': ['nonfinite', 'linear_block_failure', 'displacement_bound', 'inversion'],
                    'response_divergence': 'over the last divergence_hold_frames hold frames the maximum displacement '
                                           'increases every frame and grows by more than divergence_growth_factor',
                    'accuracy_failure': 'valid and not diverging, but the maximum relative error over frames '
                                        'exceeds accuracy_failure_max_relative_error',
                    'nonconvergence': ['stagnated', 'budget_exhausted', 'time_exhausted']},
    },
    'calibration': {
        'meaning': 'numerical-error calibration of XPBD at a fixed cost budget; c is not a tissue stiffness',
        'parameter': 'one positive compliance scale c per (variant, substeps, sweeps), uniform over elements and '
                     'frames; alpha~ = c/dt^2; XPBD is re-run with c (displacements are never rescaled)',
        'calibration_patient': 9, 'transfer_patients': [52],
        'objective': 'trajectory RMS error vs FEM frame/64 over the full protocol (ramp + hold): '
                     'sqrt(sum_f |u_f - ref_f|_M^2 / sum_f |ref_f|_M^2)',
        'eligibility': 'baseline (c = 1) trajectory class ok; a calibrated run whose class is not ok is rejected '
                       '(infinite objective); stiffness is never changed to rescue an invalid baseline',
        'search': {'grid': [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.25, 1.5],
                   'refine': 'golden section in log c on the grid neighbours of the grid minimum',
                   'refine_stop_ratio': 1.02, 'refine_max_evaluations': 8},
        'reported': ['objective', 'magnitude ratio and shape error per frame', 'ramp / hold max relative error',
                     'minimum Jacobian', 'pressure-surface area ratio', 'GPU time', 'shape-error floor'],
        'comparisons': {'calibration_effect': 'same (variant, substeps, sweeps) at c = 1: identical cost',
                        'budget_effect': 'best standard XPBD (c = 1) on the grid with GPU time <= the calibrated '
                                         'run; selected on the calibration patient only',
                        'projector_effect': 'block vs scalar at c = 1, reported separately from calibration'},
        'resolution': 'an objective difference below the reference sensitivity (frame/32 vs frame/64 trajectory '
                      'RMS) is not resolved',
        'transfer': 'c from patient 9 applied unchanged to patient 52: development transfer, not independent '
                    'validation',
    },
    'memory_limit_gb': 6.0,
    'displacement_bound': '0.25 x mesh bounding-box diagonal',
    'overall_rule': 'R1 = dynamic identity gating cases only (static identity deferred); pass iff every gating '
                    'case passes; fail/invalid in a gating case -> fail; otherwise inconclusive. '
                    'Standard XPBD, B-PXPBD and diagnostic dt are reported, not gating.',
}

TRAJECTORY_CLASS = {'nonfinite': 'validity_failure', 'linear_block_failure': 'validity_failure',
                    'displacement_bound': 'validity_failure', 'inversion': 'validity_failure',
                    'response_divergence': 'response_divergence', 'accuracy_failure': 'accuracy_failure',
                    'stagnated': 'nonconvergence', 'budget_exhausted': 'nonconvergence',
                    'time_exhausted': 'nonconvergence', 'ok': 'ok'}


def classify_trajectory(status: str, minimum_jacobians, max_displacements, hold_from_frame: int,
                        max_relative_error: float | None) -> str:
    """Status of a frame-matched trajectory per CRITERIA['trajectory'] (validity before accuracy)."""
    rule = CRITERIA['trajectory']
    if status != 'ok':
        return status
    if any(j is None or not j > 0 for j in minimum_jacobians):
        return 'inversion'
    hold = list(max_displacements[hold_from_frame:])
    k = rule['divergence_hold_frames']
    if len(hold) > k:
        tail = hold[-(k + 1):]
        if all(b > a for a, b in zip(tail, tail[1:])) and tail[-1] > rule['divergence_growth_factor'] * tail[0]:
            return 'response_divergence'
    if max_relative_error is not None and max_relative_error > rule['accuracy_failure_max_relative_error']:
        return 'accuracy_failure'
    return 'ok'

KERNEL_FAILURES = ('nonfinite', 'linear_block_failure', 'displacement_bound')
VERDICT = {'pass': 'pass', 'converged_to_different_solution': 'fail',
           'nonfinite': 'invalid', 'linear_block_failure': 'invalid', 'displacement_bound': 'invalid',
           'inversion': 'invalid', 'residual_growth': 'invalid',
           'stagnated': 'inconclusive', 'budget_exhausted': 'inconclusive', 'time_exhausted': 'inconclusive',
           'deferred_not_evaluated': 'not_evaluated'}


def criteria_digest() -> str:
    return hashlib.sha256(json.dumps(CRITERIA, sort_keys=True).encode()).hexdigest()


def freeze_path():
    return FREEZE_DIR / f"{CRITERIA['version']}.json"


def freeze(note: str = '') -> dict:
    """Write the frozen record for the current version; never overwrites a different digest."""
    from .contract import code_digest
    path = freeze_path()
    if path.exists():
        record = json.loads(path.read_text(encoding='utf-8'))
        if record['criteria_digest'] != criteria_digest():
            raise RuntimeError(f'{path.name} already frozen with a different digest; bump the version')
        return record
    record = {'version': CRITERIA['version'], 'criteria_digest': criteria_digest(), 'criteria': CRITERIA,
              'history': CRITERIA_HISTORY, 'code_digest_at_freeze': code_digest(),
              'frozen_utc': datetime.now(timezone.utc).isoformat(), 'note': note}
    FREEZE_DIR.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, indent=2, default=float), encoding='utf-8')
    return record


def require_frozen() -> dict:
    path = freeze_path()
    if not path.exists():
        raise RuntimeError(f"Criteria {CRITERIA['version']} not frozen; run calib_xpbd.gates freeze first")
    record = json.loads(path.read_text(encoding='utf-8'))
    if record['criteria_digest'] != criteria_digest():
        raise RuntimeError('Current CRITERIA differ from the frozen record; bump the version and log the change')
    return record


def classify_checkpoint(history: list[dict], residual_max: float, error_max: float, stagnation_ratio: float,
                        stagnation_consecutive: int, growth_factor: float) -> str | None:
    """Decision after the latest checkpoint; None means keep iterating."""
    last = history[-1]
    if last['minimum_jacobian'] <= 0:
        return 'inversion'
    if last['fem_residual'] <= residual_max:
        return 'pass' if last['displacement_error'] <= error_max else 'converged_to_different_solution'
    residuals = [h['fem_residual'] for h in history]
    if last['fem_residual'] > growth_factor * min(residuals):
        return 'residual_growth'
    if len(residuals) > stagnation_consecutive:
        ratios = [residuals[-k] / residuals[-k - 1] for k in range(1, stagnation_consecutive + 1)]
        if all(r > stagnation_ratio for r in ratios):
            return 'stagnated'
    return None


def static_status(info: dict, displacement_error: float) -> str:
    if info['status'] == 'converged':
        return 'pass' if displacement_error <= CRITERIA['static_identity']['displacement_error_max'] \
            else 'converged_to_different_solution'
    return info['status']


def overall(gating: list[str]) -> str:
    verdicts = [VERDICT[s] for s in gating]
    if verdicts and all(v == 'pass' for v in verdicts):
        return 'pass'
    if any(v in ('fail', 'invalid') for v in verdicts):
        return 'fail'
    return 'inconclusive'


if __name__ == '__main__':
    import sys
    if len(sys.argv) >= 2 and sys.argv[1] == 'freeze':
        frozen = freeze(' '.join(sys.argv[2:]))
        print(f"frozen {frozen['version']} {frozen['criteria_digest']}")
    else:
        print(f"{CRITERIA['version']} {criteria_digest()} frozen={freeze_path().exists()}")
