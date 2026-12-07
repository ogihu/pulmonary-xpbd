import json
from src import cycle_archive as archive


def setup(folder,monkeypatch):
    monkeypatch.setattr(archive,'reference_current',lambda report:True)
    report=dict(state='complete',passed=True,patient_id=15,steps=240,seconds=1,dt_seconds=1/240,
        model_sha256='model',signature='original_5_cycles')
    (folder/'patient_15_cycles5_dt240_level0_gpu_gpu_amg.json').write_text(json.dumps(report))
    (folder/'patient_15_first_cycle.json').write_text(json.dumps(report))
    return report


def test_resume_preserves_original_cycle_after_fine_dt_probe(tmp_path,monkeypatch):
    report=setup(tmp_path,monkeypatch)
    assert archive.preserve_first_cycle(tmp_path,15)
    report.update(steps=960,dt_seconds=1/960,signature='fine_dt')
    (tmp_path/'patient_15_first_cycle.json').write_text(json.dumps(report))
    assert archive.preserve_first_cycle(tmp_path,15)
    saved=json.loads((tmp_path/'patient_15_cycles5_first_cycle_verified.json').read_text())
    assert saved['steps']==240 and saved['signature']=='original_5_cycles'


def test_wrong_first_cycle_is_not_archived(tmp_path,monkeypatch):
    report=setup(tmp_path,monkeypatch);report['model_sha256']='other model'
    (tmp_path/'patient_15_first_cycle.json').write_text(json.dumps(report))
    assert not archive.preserve_first_cycle(tmp_path,15)
    assert not (tmp_path/'patient_15_cycles5_first_cycle_verified.json').exists()
