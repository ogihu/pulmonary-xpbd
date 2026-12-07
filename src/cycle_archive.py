"""Preserve the 240-step first cycle even after finer time studies overwrite a probe."""
import json,shutil
from .reference_provenance import reference_current


def preserve_first_cycle(folder,patient):
    tag=f'patient_{patient:02d}'
    source=folder/f'{tag}_first_cycle.json';destination=folder/f'{tag}_cycles5_first_cycle_verified.json'
    cycles=json.loads((folder/f'{tag}_cycles5_dt240_level0_gpu_gpu_amg.json').read_text(encoding='utf-8'))
    def valid(path):
        if not path.exists():return False
        report=json.loads(path.read_text(encoding='utf-8'))
        return bool(report.get('state')=='complete' and report.get('passed') is True
            and report.get('patient_id')==patient and report.get('steps')==240 and report.get('seconds')==1
            and report.get('dt_seconds')==1/240 and report.get('model_sha256')==cycles.get('model_sha256')
            and report.get('signature')==cycles.get('signature') and reference_current(report))
    if valid(destination):return True
    if not valid(source):return False
    shutil.copy2(source,destination);return True
