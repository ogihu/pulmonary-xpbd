"""Comparison report for calibrated GPU XPBD (reads saved runs; optional GPU re-timing).

Two kinds of comparison, reported separately:
  calibration effect   the same (variant, substeps, sweeps) at c = 1 (same projection count)
  practical effect     the best class-ok standard XPBD and the best B-PXPBD (c = 1, any substeps /
                       sweeps on the grid) whose GPU time does not exceed the calibrated run
Metrics: E_traj, maximum frame error, maximum nodal error, maximum / final shape error, final
magnitude ratio, per-element Jacobian difference to FEM and pressure-surface area ratio difference
to FEM (accuracy), minimum Jacobian > 0 (safety only; a lower J can be closer to FEM), static
residual of the final hold state under the original material, and GPU time. The pressure-surface
area ratio is not a lumen cross-section.

Timing: single measurements are preliminary. With --retime N every involved configuration is
re-run N times after one warm-up, in interleaved order that alternates direction per round;
min / median / max of host wall time and CUDA event time are kept with the FEM jobs that were
running. The budget pool then includes every comparator whose fastest repeat is not slower than
the calibrated run's slowest; a 'faster' / 'better within budget' verdict is withheld when time
ranges overlap and the accuracy gain does not hold against every overlapping comparator.

The 1x / 2x reference-sensitivity labels are management rules for which cases to re-check with a
finer FEM; they are not statistical significance or an error bound.

Transfer patients: configurations and c come from the calibration patient; comparators are the
configurations selected there; the budget is re-checked with times measured on the transfer
patient. The transfer patient's own best configuration is reported as a baseline-favouring oracle.

    python -B -m calib_xpbd.analyze_calibration --calibrate <json> --baselines <json> [...] [--retime 3]
        [--transfer <json> --transfer-baselines <json> [...] [--transfer-retime 3]]
"""
from __future__ import annotations

import argparse
import json
import statistics
from datetime import datetime, timezone
from pathlib import Path

from . import RESULT_ROOT
from .contract import code_digest
from .report_validation import run_validity, timing_usable
from .record_integrity import require_compatible
from .runtime_storage import ProcessLock

LOWER_IS_BETTER = ('trajectory_rms_error', 'max_relative_error', 'max_node_error', 'max_shape_error',
                   'final_shape_error', 'max_jacobian_error', 'max_area_ratio_error',
                   'final_original_material_static_residual')
RESOLUTION_RULE = ('management rule: |gain| <= s not_resolved, <= 2s borderline (re-check with a finer FEM), '
                   'else exceeds_sensitivity; s = frame/32-vs-64 trajectory difference, a sensitivity indicator, '
                   'not an error bound and not a statistical test')


def key(run):
    return run['variant'], run['substeps'], run['sweeps_per_substep'], round(float(run['compliance_scale']), 10)


def label(run):
    return f"{run['variant']} n{run['substeps']} k{run['sweeps_per_substep']} c{run['compliance_scale']:.4g}"


def metrics(run, timing=None):
    ok = [p for p in run.get('per_frame', []) if p['status'] == 'ok']

    def peak(name, fn=lambda p, n: p.get(n)):
        values = [fn(p, name) for p in ok if fn(p, name) is not None]
        return max(values) if values else None

    t = timing or {}
    validity = run_validity(run)
    return {'config': label(run), 'key': list(key(run)), 'trajectory_class': run['trajectory_class'],
            'frames_completed': run['frames_completed'],
            'trajectory_rms_error': run['trajectory_rms_error'], 'max_relative_error': run['max_relative_error'],
            'max_node_error': peak('max_node_error_over_rms_reference'),
            'max_shape_error': peak('relative_shape_error'),
            'final_shape_error': ok[-1]['relative_shape_error'] if ok else None,
            'final_magnitude_ratio': ok[-1]['magnitude_ratio'] if ok else None,
            'max_jacobian_error': peak('jacobian_max_abs_error'),
            'max_area_ratio_error': peak('area', lambda p, n: abs(p['pressure_surface_area_ratio']
                                                                - p['reference_pressure_surface_area_ratio'])
                                         if 'reference_pressure_surface_area_ratio' in p else None),
            'minimum_jacobian': min((p['minimum_jacobian'] for p in ok), default=None),
            'reference_minimum_jacobian': min((p['reference_minimum_jacobian'] for p in ok
                                               if 'reference_minimum_jacobian' in p), default=None),
            'safety_minimum_jacobian_positive': validity['valid'],
            'report_validity': validity,
            'timing_verified': timing_usable(t),
            'final_original_material_static_residual': run.get('final_original_material_static_residual'),
            'trajectory_rms_error_vs_same_step_fem': run.get('trajectory_rms_error_vs_same_step_fem'),
            'gpu_seconds': t.get('median_gpu_seconds', run['gpu_seconds']),
            'gpu_seconds_range': t.get('gpu_seconds_range', [run['gpu_seconds']] * 2),
            'gpu_event_seconds': t.get('median_gpu_event_seconds', run.get('gpu_event_seconds')),
            'timing': 'repeated' if t else 'single (preliminary)',
            'concurrent_cpu_jobs': t.get('concurrent_cpu_jobs', run.get('concurrent_cpu_jobs_at_start'))}


def compare(cal, other, sensitivity):
    if other is None:
        return None
    worse = [m for m in LOWER_IS_BETTER if cal[m] is not None and other[m] is not None and cal[m] > other[m]]
    gain = other['trajectory_rms_error'] - cal['trajectory_rms_error']
    resolution = 'not_resolved' if abs(gain) <= sensitivity else \
        'borderline' if abs(gain) <= 2 * sensitivity else 'exceeds_sensitivity'
    lo, hi = cal['gpu_seconds_range'], other['gpu_seconds_range']
    overlap = lo[0] <= hi[1] and hi[0] <= lo[1]
    time_relation = 'ranges_overlap' if overlap else ('faster' if lo[1] < hi[0] else 'slower')
    return {'comparator': other, 'objective_ratio': cal['trajectory_rms_error'] / other['trajectory_rms_error'],
            'objective_gain': gain, 'resolution': resolution, 'worse_metrics': worse,
            'safety_ok': cal['safety_minimum_jacobian_positive'] and other['safety_minimum_jacobian_positive'],
            'time_ratio_median': cal['gpu_seconds'] / other['gpu_seconds'] if other['gpu_seconds'] else None,
            'time_relation': time_relation}


def budget_pool(pool, cal, prefix):
    """Comparators not slower than the calibrated run: median <= median, plus any whose time range overlaps."""
    out = []
    for m in pool:
        if not (m['config'].startswith(prefix) and m['config'].endswith(' c1') and m['trajectory_class'] == 'ok'):
            continue
        if m['gpu_seconds'] <= cal['gpu_seconds'] or m['gpu_seconds_range'][0] <= cal['gpu_seconds_range'][1]:
            out.append(m)
    return out


def practical(cal, pool, prefix, sensitivity):
    candidates = budget_pool(pool, cal, prefix)
    if not candidates:
        return None
    best = min(candidates, key=lambda m: m['trajectory_rms_error'])
    result = compare(cal, best, sensitivity)
    beats_all = all(cal['trajectory_rms_error'] < m['trajectory_rms_error'] for m in candidates)
    exceeds = result['resolution'] == 'exceeds_sensitivity'
    result['pool'] = [m['config'] for m in candidates]
    valid = cal['report_validity']['valid'] and all(m['report_validity']['valid'] for m in candidates)
    verified = cal['timing_verified'] and all(m['timing_verified'] for m in candidates)
    result['budget_verdict'] = ('better_within_budget' if beats_all and exceeds and valid and verified
                                else 'better_within_budget_preliminary_timing' if beats_all and exceeds and valid
                                else 'withheld')
    return result


def load_runs(paths, expected=None):
    runs, sensitivity, mesh = [], None, None
    anchor = expected
    for path in paths:
        record = json.loads(Path(path).read_text(encoding='utf-8'))
        if anchor is None:
            anchor = record
        require_compatible(anchor, record)
        runs += record['runs']
        sensitivity, mesh = record['reference_sensitivity_trajectory_rms'], record['mesh']['name']
    return runs, sensitivity, mesh


def patient_of(mesh_name):
    return 0 if mesh_name == 'tube' else int(mesh_name.rsplit('_', 1)[1])


def retime(keys, repeats, patient, frames, dtype, checkpoint=None):
    """One warm-up, then `repeats` interleaved rounds alternating direction; per-key time ranges."""
    from .gates import VARIANTS
    from .run_calibration import Context
    from .run_gpu_trajectory import concurrent_cpu_jobs
    names = {v['name']: v for v in VARIANTS}
    ctx = Context(patient, frames, dtype, 3600.)
    keys = sorted(keys)
    if not keys or repeats < 1:
        raise ValueError('Timing requires configurations and positive repeat count')
    from .timing_journal import TimingJournal
    checkpoint = checkpoint or RESULT_ROOT / 'timing_checkpoints' / f'p{patient}_{datetime.now().strftime("%Y%m%dT%H%M%S%f")}.json'
    journal = TimingJournal(checkpoint, dict(keys=keys, repeats=repeats, patient=patient, frames=frames,
                                            dtype=dtype, reference=ctx.ref_hashes, code=code_digest()))
    variant, n, k, c = keys[0]
    ctx.run(names[variant], n, k, c)
    samples = {kk: {'wall': [], 'event': [], 'jobs': set(), 'checks': []} for kk in keys}
    for r in range(repeats):
        for kk in (keys if r % 2 == 0 else keys[::-1]):
            variant, n, k, c = kk
            observation = journal.get(r, kk)
            if observation is None:
                run = ctx.run(names[variant], n, k, c)
                observation = dict(check=run_validity(run, frames), wall=run['gpu_seconds'],
                                   event=run['gpu_event_seconds'], jobs=run['concurrent_cpu_jobs_at_start'],
                                   jobs_after=concurrent_cpu_jobs())
                if observation['jobs'] is None or observation['jobs_after'] is None:
                    observation['check']['valid'] = False
                    observation['check']['reasons'].append('competition_query_unknown')
                journal.add(r, kk, observation)
            samples[kk]['checks'].append(observation['check'])
            samples[kk]['wall'].append(observation['wall'])
            samples[kk]['event'].append(observation['event'])
            samples[kk]['jobs'].update(observation['jobs'] or [])
            samples[kk]['jobs'].update(observation['jobs_after'] or [])
        print(f'retime round {r + 1}/{repeats} done', flush=True)
    out = {}
    for kk, s in samples.items():
        out[kk] = {'median_gpu_seconds': statistics.median(s['wall']),
                   'gpu_seconds_range': [min(s['wall']), max(s['wall'])], 'gpu_seconds': s['wall'],
                   'median_gpu_event_seconds': statistics.median(s['event']),
                   'gpu_event_seconds_range': [min(s['event']), max(s['event'])],
                   'concurrent_cpu_jobs': sorted(s['jobs']), 'run_checks': s['checks']}
    concurrent = concurrent_cpu_jobs()
    return out, {'repeats': repeats, 'warmup': 1, 'order': 'interleaved, direction alternating per round',
                 'concurrent_cpu_jobs_after': concurrent, 'checkpoint': str(checkpoint),
                 'sessions': journal.data['sessions'], 'resumed': journal.data['sessions'] > 1}


def calibration_rows(calibrate, baseline_runs, sensitivity, timing):
    pool = [metrics(r, timing.get(key(r))) for r in baseline_runs if float(r['compliance_scale']) == 1.]
    rows = []
    for entry in calibrate['configs']:
        if entry['status'] != 'calibrated':
            rows.append({'config': label(entry['baseline']), 'status': entry['status'],
                         'baseline': metrics(entry['baseline'])})
            continue
        cal = metrics(entry['best'], timing.get(key(entry['best'])))
        same = metrics(entry['baseline'], timing.get(key(entry['baseline'])))
        rows.append({'config': cal['config'], 'status': 'calibrated', 'calibrated': cal,
                     'calibration_effect_same_config': compare(cal, same, sensitivity),
                     'practical_best_standard': practical(cal, pool, 'standard_', sensitivity),
                     'practical_best_bpxpbd': practical(cal, pool, 'bpxpbd_', sensitivity),
                     'reference_comparisons_not_additive': {'vs_same_step_fem': cal['trajectory_rms_error_vs_same_step_fem'],
                                     'baseline_vs_same_step_fem': same['trajectory_rms_error_vs_same_step_fem'],
                                     'fem_time_step_sensitivity_n_vs_64': sensitivity if entry['substeps'] == 32 else None}})
    return rows


def involved_keys(rows, baseline_runs):
    keys = set()
    for row in rows:
        if row['status'] != 'calibrated':
            continue
        keys.add(tuple(row['calibrated']['key']))
        keys.add(tuple(row['calibration_effect_same_config']['comparator']['key']))
        limit = row['calibrated']['gpu_seconds'] * 1.5
        keys |= {key(r) for r in baseline_runs if float(r['compliance_scale']) == 1.
                 and r['trajectory_class'] == 'ok' and r['gpu_seconds'] <= limit
                 and r['variant'].startswith(('standard_', 'bpxpbd_'))}
    return keys


def transfer_rows(transfer, calib_rows, t_runs, sensitivity, timing):
    pool = {m['config']: m for m in (metrics(r, timing.get(key(r))) for r in t_runs
                                     if float(r['compliance_scale']) == 1.)}
    selected = {row['config']: row for row in calib_rows if row['status'] == 'calibrated'}
    rows = []
    for entry in transfer['configs']:
        if entry['status'] != 'transferred':
            rows.append({'config': label(entry['baseline']), 'status': entry['status'],
                         'baseline': metrics(entry['baseline'])})
            continue
        cal = metrics(entry['transferred'], timing.get(key(entry['transferred'])))
        same = metrics(entry['baseline'], timing.get(key(entry['baseline'])))
        source = selected.get(cal['config'])
        row = {'config': cal['config'], 'status': 'transferred', 'calibrated': cal,
               'calibration_effect_same_config': compare(cal, same, sensitivity)}
        for name in ('practical_best_standard', 'practical_best_bpxpbd'):
            chosen = source and source[name] and source[name]['comparator']['config']
            comparator = pool.get(chosen) if chosen else None
            result = compare(cal, comparator, sensitivity)
            if result:
                result['selected_on'] = 'calibration patient'
                result['budget_recheck_on_transfer'] = (comparator['gpu_seconds'] <= cal['gpu_seconds']
                                                        or result['time_relation'] == 'ranges_overlap')
            row[f'{name}_selected_on_calibration_patient'] = result
        row['oracle_best_standard_on_transfer'] = practical(cal, list(pool.values()), 'standard_', sensitivity)
        rows.append(row)
    return rows


def print_rows(title, rows):
    print(f'\n== {title}')
    for row in rows:
        if row['status'] not in ('calibrated', 'transferred'):
            print(f"{row['config']:36s} {row['status']}")
            continue
        cal = row['calibrated']
        print(f"{row['config']:36s} E {cal['trajectory_rms_error']:.4e} t {cal['gpu_seconds']:.2f}s "
              f"[{cal['gpu_seconds_range'][0]:.2f}-{cal['gpu_seconds_range'][1]:.2f}] "
              f"J>0 {cal['safety_minimum_jacobian_positive']} ({cal['timing']})")
        for name, value in row.items():
            if name in ('config', 'status', 'calibrated', 'error_split'):
                continue
            if value is None:
                print(f'    {name}: none within budget')
            elif isinstance(value, dict) and 'objective_ratio' in value:
                extra = value.get('budget_verdict') or value.get('budget_recheck_on_transfer')
                print(f"    {name}: {value['comparator']['config']} x{value['objective_ratio']:.3f} "
                      f"{value['resolution']}, time {value['time_relation']}"
                      f"{', verdict ' + str(extra) if extra is not None else ''}"
                      f"{', worse: ' + ','.join(value['worse_metrics']) if value['worse_metrics'] else ''}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--calibrate', required=True)
    parser.add_argument('--baselines', nargs='+', required=True)
    parser.add_argument('--transfer')
    parser.add_argument('--transfer-baselines', nargs='+')
    parser.add_argument('--retime', type=int, default=0)
    parser.add_argument('--transfer-retime', type=int, default=0)
    parser.add_argument('--timing-checkpoint')
    parser.add_argument('--transfer-timing-checkpoint')
    args = parser.parse_args()
    calibrate = json.loads(Path(args.calibrate).read_text(encoding='utf-8'))
    baseline_runs, sensitivity, mesh = load_runs(args.baselines, calibrate)
    timing, timing_info = {}, {'repeats': 0}
    rows = calibration_rows(calibrate, baseline_runs, sensitivity, timing)
    if args.retime:
        timing, timing_info = retime(involved_keys(rows, baseline_runs), args.retime, patient_of(mesh),
                                     calibrate['frames'], calibrate['dtype'], args.timing_checkpoint)
        rows = calibration_rows(calibrate, baseline_runs, sensitivity, timing)
    report = {'calibrate': args.calibrate, 'baselines': args.baselines, 'reference_sensitivity': sensitivity,
              'resolution_rule': RESOLUTION_RULE, 'timing': timing_info,
              'timing_samples': {label({'variant': k[0], 'substeps': k[1], 'sweeps_per_substep': k[2],
                                        'compliance_scale': k[3]}): v for k, v in timing.items()},
              'calibration_patient': rows, 'code_digest': code_digest(),
              'created_utc': datetime.now(timezone.utc).isoformat()}
    print_rows(f'calibration patient ({mesh})', rows)
    if args.transfer:
        transfer = json.loads(Path(args.transfer).read_text(encoding='utf-8'))
        t_runs, t_sens, t_mesh = load_runs(args.transfer_baselines, transfer)
        t_timing, t_info = {}, {'repeats': 0}
        trows = transfer_rows(transfer, rows, t_runs, t_sens, t_timing)
        if args.transfer_retime:
            keys = {tuple(r['calibrated']['key']) for r in trows if r['status'] == 'transferred'}
            for r in trows:
                for name, value in r.items():
                    if isinstance(value, dict) and 'comparator' in value:
                        keys.add(tuple(value['comparator']['key']))
            t_timing, t_info = retime(keys, args.transfer_retime, patient_of(t_mesh), transfer['frames'],
                                      transfer['dtype'], args.transfer_timing_checkpoint)
            trows = transfer_rows(transfer, rows, t_runs, t_sens, t_timing)
        report['transfer'] = {'path': args.transfer, 'baselines': args.transfer_baselines,
                              'reference_sensitivity': t_sens, 'timing': t_info,
                              'timing_samples': {str(k): v for k, v in t_timing.items()}, 'rows': trows}
        print_rows(f'transfer ({t_mesh})', trows)
    out = RESULT_ROOT / 'calibration'
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"report_{datetime.now().strftime('%Y%m%dT%H%M%S')}.json"
    from .runtime_storage import atomic_json
    atomic_json(path, report)
    print(path)


if __name__ == '__main__':
    with ProcessLock(RESULT_ROOT / 'locks' / 'gpu.lock'):
        main()
