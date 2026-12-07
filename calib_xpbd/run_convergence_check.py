"""R1 gate on patient meshes with pre-registered criteria (calib_xpbd.gates.CRITERIA).

Stage `dynamic`: one implicit-Euler step from rest. Each dt is a separate one-step
diagnosis (different end times), not a frame-matched substep comparison.
Stage `static`: FEM static equilibrium vs the XPBD zero-velocity fixed point, a separate
equilibrium procedure whose map count is not a dynamic cost.
Heavy: blocked while the E revalidation runs unless --allow-concurrent is given.

    python -B -m calib_xpbd.run_convergence_check --patients 9 --stage dynamic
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
from .gates import (CRITERIA, KERNEL_FAILURES, VERDICT, classify_checkpoint, criteria_digest, overall,
                    require_frozen, static_status)
from .guard import memory_bytes, require_idle, require_memory
from .mesh import load_patient
from .metrics import error_decomposition, jacobians, state_metrics
from .xpbd_stvk import XPBD


GATING = 'consistent_block'


def make_solver(mesh, young, variant):
    return XPBD(mesh, young, 'stvk', variant['projector'], update=variant['update'], zeta=variant.get('zeta', 0.5))


def dynamic_case(mesh, fem, young, pressure, dt, variant):
    rule = CRITERIA['dynamic_identity']
    solver = make_solver(mesh, young, variant)
    zero = np.zeros_like(mesh.rest)
    reference, _, fem_info = fem.dynamic_step(zero, zero, pressure, dt)
    x, predictor, applied = solver.begin(zero, zero, pressure, dt)
    done, history, start, status = 0, [], time.perf_counter(), 'budget_exhausted'
    previous = x.copy()
    for target in rule['checkpoints']:
        if target > rule['max_sweeps']:
            break
        kernel, failed = solver.iterate(x, applied, pressure, dt, target - done, done)
        if kernel != 'ok':
            status = kernel
            history.append({'sweeps': done + failed, 'kernel_status': kernel})
            break
        done = target
        metrics, _ = state_metrics(x, reference, mesh, fem.mass, fem, pressure, predictor, dt)
        entry = {'sweeps': done, 'fem_residual': metrics['fem_equation_relative_residual'],
                 'displacement_error': metrics['relative_total'], 'minimum_jacobian': metrics['minimum_jacobian'],
                 'state_change_max_m': float(np.abs(x - previous).max()), 'seconds': time.perf_counter() - start,
                 **metrics}
        previous = x.copy()
        history.append(entry)
        decision = classify_checkpoint([h for h in history if 'fem_residual' in h], rule['fem_residual_max'],
                                       rule['displacement_error_max'], rule['stagnation_ratio'],
                                       rule['stagnation_consecutive'], rule['growth_factor'])
        if decision:
            status = decision
            break
        if time.perf_counter() - start > rule['max_seconds_per_case']:
            status = 'time_exhausted'
            break
    return {'variant': variant['name'], 'solver': solver.describe(), 'dt_s': dt, 'fem_step': fem_info,
            'status': status, 'verdict': VERDICT[status], 'sweeps_used': done, 'counts': solver.counts(done, 1),
            'history': history, 'memory': memory_bytes()}


def static_case(mesh, fem, young, pressure, variant, reference):
    rule = CRITERIA['static_identity']
    solver = make_solver(mesh, young, variant)
    u, info = solver.quasi_static_fixed_point(
        pressure, rule['map_dt_s'], rule['iterations_per_map'], lambda state: fem.residual(state, pressure)[1],
        residual_tolerance=rule['fem_static_residual_max'], change_tolerance=rule['map_change_max'],
        max_maps=rule['max_maps'], max_seconds=rule['max_seconds'], anderson=rule['anderson'])
    finite = bool(np.isfinite(u).all())
    error = error_decomposition(u, reference, mesh, fem.mass) if finite else None
    if error:
        error.pop('shape_error_field')
    status = static_status(info, error['relative_total'] if error else float('inf')) \
        if info['status'] not in KERNEL_FAILURES else info['status']
    return {'variant': variant['name'], 'solver': solver.describe(), 'status': status, 'verdict': VERDICT[status],
            'fixed_point': info,
            'error_vs_fem_static': error, 'minimum_jacobian': float(jacobians(mesh, u).min()) if finite else None,
            'memory': memory_bytes()}


def run_patient(patient_id, young, pressure_mmhg, stages, memory_limit):
    mesh = load_patient(patient_id)
    nodes, tets = len(mesh.rest), len(mesh.tets)
    estimate = XPBD.estimate_bytes(nodes, tets, True, 'scalar')
    if estimate > memory_limit * 2**30:
        raise MemoryError(f'XPBD state estimate {estimate / 2**30:.2f} GB exceeds limit')
    pressure = CONTRACT.pressure_pa(pressure_mmhg)
    fem = P1FEM(mesh, young, 'stvk')
    record = {'mesh': mesh.summary(), 'young_kpa': young, 'pressure_mmhg': pressure_mmhg,
              'xpbd_state_estimate_bytes': estimate, 'dynamic': [], 'static': [], 'gating': []}
    if 'dynamic' in stages:
        rule = CRITERIA['dynamic_identity']
        for dt in [rule['gating_dt_s']] + rule['diagnostic_dt_s']:
            for variant in CRITERIA['variants']:
                case = dynamic_case(mesh, fem, young, pressure, dt, variant)
                case['gating'] = variant['name'] == GATING and dt == rule['gating_dt_s']
                record['dynamic'].append(case)
                if case['gating']:
                    record['gating'].append(case['status'])
                print(f"patient {patient_id:02d} dynamic dt={dt:.2e} {variant['name']}: "
                      f"{case['status']} after {case['sweeps_used']} sweeps", flush=True)
                require_memory(memory_limit, f'patient {patient_id} dynamic')
    if 'static' in stages:
        reference, static_info = fem.static(pressure)
        record['fem_static'] = static_info
        for variant in CRITERIA['variants']:
            case = static_case(mesh, fem, young, pressure, variant, reference)
            case['gating'] = variant['name'] == GATING
            record['static'].append(case)
            if case['gating']:
                record['gating'].append(case['status'])
            print(f"patient {patient_id:02d} static {variant['name']}: {case['status']}", flush=True)
            require_memory(memory_limit, f'patient {patient_id} static')
    record['patient_verdict'] = overall(record['gating'])
    return record


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--patients', type=int, nargs='+', default=[9])
    parser.add_argument('--stage', choices=['dynamic', 'static', 'both'], default='dynamic')
    parser.add_argument('--young-kpa', type=float, default=206)
    parser.add_argument('--pressure-mmhg', type=float, default=10)
    parser.add_argument('--allow-concurrent', action='store_true')
    args = parser.parse_args()
    require_idle(args.allow_concurrent)
    frozen = require_frozen()
    stages = ('dynamic', 'static') if args.stage == 'both' else (args.stage,)
    if 'static' in stages and CRITERIA['static_identity'].get('status') == 'deferred_not_evaluated':
        raise SystemExit(f"Static identity is deferred in {CRITERIA['version']}; run --stage dynamic")
    out = RESULT_ROOT / 'r1_convergence'
    out.mkdir(parents=True, exist_ok=True)
    result = {'purpose': 'R1 gate: XPBD vs same-physics P1 StVK FEM on patient meshes',
              'started_utc': datetime.now(timezone.utc).isoformat(), 'stages': stages,
              'criteria': CRITERIA, 'criteria_digest': criteria_digest(), 'criteria_frozen_utc': frozen['frozen_utc'],
              'contract': CONTRACT.to_dict(),
              'contract_digest': CONTRACT.digest(), 'code_digest': code_digest(), 'patients': {}}
    path = out / f"r1_{args.stage}_{datetime.now().strftime('%Y%m%dT%H%M%S')}.json"
    for patient_id in args.patients:
        result['patients'][str(patient_id)] = run_patient(patient_id, args.young_kpa, args.pressure_mmhg, stages,
                                                          CRITERIA['memory_limit_gb'])
        path.write_text(json.dumps(result, indent=2, default=float), encoding='utf-8')
    gating = [s for p in result['patients'].values() for s in p['gating']]
    result['r1_verdict_for_run_stages'] = overall(gating)
    result['finished_utc'] = datetime.now(timezone.utc).isoformat()
    path.write_text(json.dumps(result, indent=2, default=float), encoding='utf-8')
    print(f"R1 ({'+'.join(stages)}): {result['r1_verdict_for_run_stages']}  ->  {path}")


if __name__ == '__main__':
    main()
