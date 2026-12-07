"""Budget-wise compliance table: one c per (variant, substeps, sweeps), built from a calibrate run.

The GPU solver only receives c; this module decides it. Each entry is the best value within the
searched range under the frozen selection rule, not a global optimum. Neighbourhood intervals,
invalid scales and the count of local minima are diagnostics; they are not part of the selection
rule (changing the rule needs a new development version).
"""
from __future__ import annotations

import hashlib
import json
import math
import statistics
from pathlib import Path

MEANING = ('compensation of the total numerical bias of a limited XPBD budget (sweeps and substep time '
           'step) so that XPBD approximates the original FEM response; c rescales the compliance and so '
           'changes the stiffness of the computed model; it is not a tissue stiffness and does not make '
           'XPBD solve the original equations more accurately')
NEAR_BEST_FACTOR = 1.1


def _interval(values, center, accept):
    """Contiguous run of evaluated scales around `center` whose objective satisfies `accept`."""
    scales = sorted(values)
    lo = hi = scales.index(center)
    while lo > 0 and accept(values[scales[lo - 1]]):
        lo -= 1
    while hi < len(scales) - 1 and accept(values[scales[hi + 1]]):
        hi += 1
    return [scales[lo], scales[hi]]


def local_minima(values) -> int:
    scales = sorted(values)
    finite = [values[c] for c in scales]
    count = 0
    for i, v in enumerate(finite):
        if not math.isfinite(v):
            continue
        left = finite[i - 1] if i > 0 else math.inf
        right = finite[i + 1] if i < len(finite) - 1 else math.inf
        count += v < left and v < right
    return count


def entry(config, grid):
    values = {float(c): float(v) for c, v in config['evaluations'].items()}
    best = min(values, key=lambda c: abs(c - config['best_compliance_scale']))
    base = config['baseline']['trajectory_rms_error']
    times = [config['baseline']['gpu_seconds'], config['best']['gpu_seconds']] + \
        [o['gpu_seconds'] for o in config['others']]
    return {'variant': config['variant'], 'substeps': config['substeps'],
            'sweeps_per_substep': config['sweeps_per_substep'], 'compliance_scale': config['best_compliance_scale'],
            'selection': 'best within the searched range (frozen grid + log golden refinement); not a global optimum',
            'searched_range': [min(values), max(values)], 'grid_range': [grid[0], grid[-1]],
            'at_grid_edge': config['at_grid_edge'],
            'objective': config['best_objective'], 'baseline_objective': base,
            'objective_ratio': config['best_objective'] / base,
            'improvement_interval': _interval(values, best, lambda v: v < base),
            'near_best_interval': _interval(values, best, lambda v: v <= NEAR_BEST_FACTOR * config['best_objective']),
            'near_best_factor': NEAR_BEST_FACTOR,
            'invalid_scales': sorted(c for c, v in values.items() if not math.isfinite(v)),
            'evaluations': len(values), 'local_minima': local_minima(values),
            'gpu_seconds_over_evaluations': {'min': min(times), 'median': statistics.median(times), 'max': max(times),
                                             'note': 'same projection count for every c; spread = timing variation'}}


def build(calibrate: dict, source_path: str | Path) -> dict:
    grid = calibrate['protocol']['search']['grid']
    data = Path(source_path).read_bytes()
    return {'meaning': MEANING, 'source': str(source_path), 'source_sha256': hashlib.sha256(data).hexdigest(),
            'mesh': calibrate['mesh'], 'reference': calibrate['reference'],
            'reference_sha256': calibrate['reference_sha256'],
            'criteria_version': calibrate['criteria_version'], 'criteria_digest': calibrate['criteria_digest'],
            'contract_digest': calibrate['contract_digest'], 'code_digest': calibrate['code_digest'],
            'entries': [entry(c, grid) for c in calibrate['configs'] if c['status'] == 'calibrated'],
            'not_calibrated': [{'variant': c['variant'], 'substeps': c['substeps'],
                                'sweeps_per_substep': c['sweeps_per_substep'], 'status': c['status'],
                                'baseline_trajectory_status': c['baseline']['trajectory_status']}
                               for c in calibrate['configs'] if c['status'] != 'calibrated']}


def load(path: str | Path) -> dict:
    """A table file, or a calibrate-stage record converted on the fly."""
    record = json.loads(Path(path).read_text(encoding='utf-8'))
    return record if 'entries' in record else build(record, path)


def lookup(table: dict, variant: str, substeps: int, sweeps: int):
    return next((e for e in table['entries'] if (e['variant'], e['substeps'], e['sweeps_per_substep'])
                 == (variant, substeps, sweeps)), None)
