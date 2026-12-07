"""Fixed common-coefficient development transfer. No re-fitting; resumable per configuration.

Separate post-hoc experiment, not a change to frozen R1 gates. Times are exploratory.
"""
import argparse
import json
from pathlib import Path
from datetime import datetime, timezone
from . import RESULT_ROOT
from .contract import CONTRACT, code_digest
from .gates import VARIANTS, criteria_digest
from .record_integrity import file_sha256
from .report_validation import run_validity
from .runtime_storage import ProcessLock, atomic_json


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--source', required=True)
    parser.add_argument('--selection', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    source_path, selection_path, output = map(Path, (args.source, args.selection, args.output))
    source = json.loads(source_path.read_text(encoding='utf-8'))
    selection = json.loads(selection_path.read_text(encoding='utf-8'))
    if source['contract_digest'] != CONTRACT.digest() or source['criteria_digest'] != criteria_digest():
        raise ValueError('Source contract or criteria mismatch')
    if Path(selection['source']).resolve() != source_path.resolve():
        raise ValueError('Selection source mismatch')
    coefficient = selection['best_common']['c']
    configs = [{k: e[k] for k in ('variant', 'substeps', 'sweeps_per_substep')}
               for e in source['configs'] if e['status'] == 'calibrated']
    signature = dict(source_sha256=file_sha256(source_path), selection_sha256=file_sha256(selection_path),
                     code_digest=code_digest(), coefficient=coefficient, patient=52,
                     frames=source['frames'], dtype=source['dtype'], configs=configs)
    if output.exists():
        record = json.loads(output.read_text(encoding='utf-8'))
        if record['signature'] != signature:
            raise ValueError('Checkpoint identity differs; use a new output path')
        if record.get('finished_utc'):
            print('Already complete; no overwrite', flush=True)
            return
    else:
        record = {'signature': signature, 'protocol': 'post-hoc fixed common coefficient transfer on development patient 52',
                  'timing_use': 'exploratory, not independent benchmark', 'runs': [],
                  'started_utc': datetime.now(timezone.utc).isoformat()}
        atomic_json(output, record)
    from .run_calibration import Context
    ctx = Context(52, source['frames'], source['dtype'], 600.)
    header = ctx.header('common_coefficient_followup')
    if record.get('reference_sha256', header['reference_sha256']) != header['reference_sha256']:
        raise ValueError('Reference changed since checkpoint')
    record['reference_sha256'] = header['reference_sha256']
    record['header'] = header
    names = {v['name']: v for v in VARIANTS}
    done = {(r['variant'], r['substeps'], r['sweeps_per_substep']) for r in record['runs']}
    for c in configs:
        key = (c['variant'], c['substeps'], c['sweeps_per_substep'])
        if key in done:
            continue
        run = ctx.run(names[key[0]], key[1], key[2], coefficient)
        run['followup_validity'] = run_validity(run, source['frames'])
        record['runs'].append(run)
        atomic_json(output, record)
        print(f'{len(record["runs"])}/{len(configs)} {key} {run["trajectory_class"]} E={run["trajectory_rms_error"]}', flush=True)
    record['finished_utc'] = datetime.now(timezone.utc).isoformat()
    atomic_json(output, record)


if __name__ == '__main__':
    with ProcessLock(RESULT_ROOT / 'locks' / 'gpu.lock'):
        main()
