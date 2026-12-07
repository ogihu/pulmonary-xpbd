"""Budget-wise compliance calibration of GPU XPBD per CRITERIA['calibration'].

Stage `calibrate` (patient 9): for each (variant, substeps, sweeps) with a valid baseline (c = 1,
trajectory class ok) search one positive compliance scale c on the frozen grid, then refine
by golden section in log c; the result is written as a budget-wise table (calibration_table).
Stage `transfer` (patient 52): rerun the baseline and the table's c unchanged. c changes the
computed model stiffness to compensate the budget's numerical bias; it is not a tissue stiffness.

    python -B -m calib_xpbd.run_calibration --stage calibrate --patient 9 --substeps 32 --sweeps 1 2 4 8
    python -B -m calib_xpbd.run_calibration --stage transfer --patient 52 --source <table or calibrate json>
"""
from __future__ import annotations

import argparse
import json
import math
import time
from datetime import datetime, timezone

from . import RESULT_ROOT
from .contract import CONTRACT, code_digest
from .gates import CRITERIA, VARIANTS, criteria_digest, require_frozen
from .guard import memory_bytes, require_idle
from .mesh import load_patient, tube
from . import calibration_table
from .fem_p1 import P1FEM
from .run_gpu_trajectory import ReferenceData, load_reference, run_config, trajectory_rms, weights_of
from .trajectory import ramp_hold
from .runtime_storage import atomic_json, ProcessLock

GOLDEN = (math.sqrt(5) - 1) / 2


def golden_search(evaluate, grid, stop_ratio, max_evaluations):
    """Minimise evaluate(c) (inf = rejected) on the grid, then golden section in log c around the minimum.

    Returns (best c, best value, {c: value} of every evaluation)."""
    values = {c: evaluate(c) for c in grid}
    i = min(range(len(grid)), key=lambda j: values[grid[j]])
    if not math.isfinite(values[grid[i]]):
        return None, math.inf, values
    lo, hi = math.log(grid[max(i - 1, 0)]), math.log(grid[min(i + 1, len(grid) - 1)])

    def f(x):
        c = math.exp(x)
        if c not in values:
            values[c] = evaluate(c)
        return values[c]

    x1, x2 = hi - GOLDEN * (hi - lo), lo + GOLDEN * (hi - lo)
    f1, f2, used = f(x1), f(x2), 2
    while used < max_evaluations and hi - lo > math.log(stop_ratio):
        if f1 <= f2:
            hi, x2, f2 = x2, x1, f1
            x1 = hi - GOLDEN * (hi - lo)
            f1 = f(x1)
        else:
            lo, x1, f1 = x1, x2, f2
            x2 = lo + GOLDEN * (hi - lo)
            f2 = f(x2)
        used += 1
    best = min(values, key=values.get)
    return best, values[best], values


def summary(run):
    keep = ('variant', 'substeps', 'sweeps_per_substep', 'compliance_scale', 'trajectory_status', 'trajectory_class',
            'frames_completed', 'gpu_seconds', 'gpu_event_seconds', 'trajectory_rms_error', 'max_relative_error',
            'trajectory_rms_error_vs_same_step_fem', 'final_original_material_static_residual',
            'ramp_max_relative_error', 'hold_max_relative_error', 'final')
    return {k: run.get(k) for k in keep}


class Context:
    def __init__(self, patient, frames, dtype, max_seconds):
        c = CRITERIA['calibration']
        self.mesh = tube() if patient == 0 else load_patient(patient)
        self.young, self.pressure_mmhg, self.ramp = 206., 10., 0.1
        self.base, record, refs, self.ref_hashes = load_reference(self.mesh.name, self.young, self.pressure_mmhg,
                                                                  self.ramp, frames)
        self.frames, self.dtype, self.max_seconds = frames, dtype, max_seconds
        self.weights = weights_of(self.mesh, self.mesh.lumped_mass(CONTRACT.density_kg_m3))
        self.sensitivity = trajectory_rms(list(refs[32]), refs[64], self.weights)
        self.hold_from = int(round(self.ramp / CONTRACT.frame_dt_s))
        self.load = ramp_hold(CONTRACT.pressure_pa(self.pressure_mmhg), self.ramp)
        self.reference = ReferenceData(self.mesh, refs, P1FEM(self.mesh, self.young, 'stvk'),
                                       self.load(frames * CONTRACT.frame_dt_s))
        self.protocol = c

    def run(self, variant, n, k, scale):
        return run_config(self.mesh, self.young, variant, n, k, scale, self.dtype, self.load, self.frames,
                          self.reference, self.weights, self.hold_from, self.max_seconds)

    def header(self, stage):
        from .execution_evidence import environment_record
        return {'execution_environment': environment_record(), 'stage': stage, 'mesh': self.mesh.summary(), 'reference': self.base.name,
                'reference_sha256': self.ref_hashes, 'reference_sensitivity_trajectory_rms': self.sensitivity,
                'frames': self.frames, 'hold_from_frame': self.hold_from, 'dtype': self.dtype,
                'young_kpa': self.young, 'pressure_mmhg': self.pressure_mmhg, 'ramp_s': self.ramp,
                'criteria_version': CRITERIA['version'], 'criteria_digest': criteria_digest(),
                'contract_digest': CONTRACT.digest(), 'code_digest': code_digest(),
                'started_utc': datetime.now(timezone.utc).isoformat(),
                'note': 'compliance_scale is a numerical calibration factor, not a tissue stiffness'}


def calibrate(ctx, variants, substeps, sweeps, write):
    search = ctx.protocol['search']
    configs = []
    for n in substeps:
        for k in sweeps:
            for variant in variants:
                runs = {}

                def evaluate(c):
                    runs[c] = ctx.run(variant, n, k, c)
                    r = runs[c]
                    ok = r['trajectory_class'] == 'ok'
                    print(f"  {variant['name']:16s} n{n} k{k} c={c:.4f} {r['trajectory_status']:18s} "
                          f"E {r['trajectory_rms_error'] or float('nan'):.4e} gpu {r['gpu_seconds']:.1f}s", flush=True)
                    return r['trajectory_rms_error'] if ok else math.inf

                entry = {'variant': variant['name'], 'substeps': n, 'sweeps_per_substep': k}
                base = evaluate(1.0)
                entry['baseline'] = runs[1.0]
                if not math.isfinite(base):
                    entry['status'] = 'ineligible_baseline'
                else:
                    best, value, values = _search_with_baseline(evaluate, search, base)
                    entry.update(status='calibrated', best_compliance_scale=best, best_objective=value,
                                 objective_ratio=value / base,
                                 gain_exceeds_reference_sensitivity=(base - value) > ctx.sensitivity,
                                 at_grid_edge=best in (search['grid'][0], search['grid'][-1]),
                                 evaluations={f'{c:.6g}': v for c, v in sorted(values.items())},
                                 best=runs[best],
                                 others=[summary(r) for c, r in sorted(runs.items()) if c not in (1.0, best)])
                    print(f"{variant['name']} n{n} k{k}: c* {best:.4f} E {value:.4e} / baseline {base:.4e} "
                          f"(ratio {value / base:.3f})", flush=True)
                configs.append(entry)
                write(configs)
    return configs


def _search_with_baseline(evaluate, search, baseline_value):
    cache = {1.0: baseline_value}

    def cached(c):
        if c not in cache:
            cache[c] = evaluate(c)
        return cache[c]
    return golden_search(cached, search['grid'], search['refine_stop_ratio'], search['refine_max_evaluations'])


def transfer(ctx, table, write):
    """Apply the calibration-patient table unchanged (no refit on the transfer patient)."""
    names = {v['name']: v for v in VARIANTS}
    configs = []
    sources = [(e, 'calibrated') for e in table['entries']] + [(e, e['status']) for e in table['not_calibrated']]
    for src, source_status in sources:
        entry = {k: src[k] for k in ('variant', 'substeps', 'sweeps_per_substep')}
        variant, n, k = names[src['variant']], src['substeps'], src['sweeps_per_substep']
        base = ctx.run(variant, n, k, 1.0)
        entry['baseline'] = base
        if source_status != 'calibrated':
            entry['status'] = 'not_calibrated_on_source'
        else:
            c = calibration_table.lookup(table, src['variant'], n, k)['compliance_scale']
            run = ctx.run(variant, n, k, c)
            b, e = base['trajectory_rms_error'], run['trajectory_rms_error']
            entry.update(status='transferred', compliance_scale=c, transferred=run,
                         objective_ratio=(e / b) if (b and e is not None) else None,
                         gain_exceeds_reference_sensitivity=(b is not None and e is not None
                                                             and (b - e) > ctx.sensitivity))
        print(f"{entry['variant']} n{n} k{k}: baseline {base['trajectory_status']} "
              f"E {base['trajectory_rms_error'] or float('nan'):.4e}; {entry['status']} "
              f"ratio {entry.get('objective_ratio') or float('nan'):.3f}", flush=True)
        configs.append(entry)
        write(configs)
    return configs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--stage', choices=['calibrate', 'transfer'], required=True)
    parser.add_argument('--patient', type=int, required=True, help='0 = test tube (development only)')
    parser.add_argument('--frames', type=int, default=48)
    parser.add_argument('--variants', nargs='+', default=['standard_block', 'standard_scalar', 'bpxpbd_scalar'])
    parser.add_argument('--substeps', type=int, nargs='+', default=[32])
    parser.add_argument('--sweeps', type=int, nargs='+', default=[1, 2, 4, 8])
    parser.add_argument('--source', help='calibrate-stage JSON for --stage transfer')
    parser.add_argument('--dtype', default='float32', choices=['float32', 'float64'])
    parser.add_argument('--max-seconds', type=float, default=600.)
    args = parser.parse_args()
    frozen = require_frozen()
    protocol = CRITERIA['calibration']
    if args.stage == 'calibrate' and args.patient not in (0, protocol['calibration_patient']):
        raise SystemExit('calibration is fitted on the calibration patient only')
    if args.stage == 'transfer' and (args.patient not in protocol['transfer_patients'] or not args.source):
        raise SystemExit('transfer needs a transfer patient and --source')
    require_idle()
    ctx = Context(args.patient, args.frames, args.dtype, args.max_seconds)
    out = RESULT_ROOT / 'calibration'
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{args.stage}_{ctx.mesh.name}_{datetime.now().strftime('%Y%m%dT%H%M%S')}.json"
    record = ctx.header(args.stage)
    record['criteria_frozen_utc'] = frozen['frozen_utc']
    record['protocol'] = protocol

    def write(configs):
        record['configs'] = configs
        atomic_json(path, record)

    print(f'reference sensitivity {ctx.sensitivity:.3e}', flush=True)
    start = time.perf_counter()
    if args.stage == 'calibrate':
        names = {v['name']: v for v in VARIANTS}
        calibrate(ctx, [names[v] for v in args.variants], args.substeps, args.sweeps, write)
    else:
        table = calibration_table.load(args.source)
        if table['contract_digest'] != CONTRACT.digest() or table['criteria_digest'] != criteria_digest():
            raise ValueError('Transfer source physics contract or criteria differ')
        record['source'] = {'path': args.source, 'table_source': table['source'],
                            'table_source_sha256': table['source_sha256'], 'mesh': table['mesh'],
                            'criteria_digest': table['criteria_digest']}
        transfer(ctx, table, write)
    record.update(host_memory=memory_bytes(), wall_seconds=time.perf_counter() - start,
                  finished_utc=datetime.now(timezone.utc).isoformat())
    atomic_json(path, record)
    print(path)
    if args.stage == 'calibrate':
        table_path = path.with_name(path.name.replace('calibrate_', 'table_'))
        atomic_json(table_path, calibration_table.build(record, path))
        print(table_path)


if __name__ == '__main__':
    with ProcessLock(RESULT_ROOT / 'locks' / 'gpu.lock'):
        main()
