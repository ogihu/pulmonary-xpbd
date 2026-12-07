import json
from src import p2_spatial_requalification as bridge


def test_historical_pass_requires_current_requalification_and_unchanged_artifacts(tmp_path,monkeypatch):
    monkeypatch.setattr(bridge,'implementation_digest',lambda:'new_code')
    monkeypatch.setattr(bridge,'bridge_digest',lambda:'bridge_code')
    record={'state':'complete','passed':True,'implementation_sha256':'old_code'}
    source=tmp_path/'patient52_P2_spatial_convergence.json'
    source.write_text(json.dumps(record),encoding='utf-8')
    assert not bridge.accepted_spatial(record,tmp_path)
    paths=[tmp_path/'level0.npz',tmp_path/'level1.npz']
    for path in paths:path.write_bytes(b'unchanged displacement fixture')
    receipt={'state':'complete','passed':True,'implementation_sha256':'bridge_code',
        'historical_implementation_sha256':'old_code','source_record_sha256':bridge.file_hash(source),
        'artifact_sha256':{path.name:bridge.file_hash(path) for path in paths}}
    (tmp_path/'patient52_P2_spatial_requalification.json').write_text(json.dumps(receipt),encoding='utf-8')
    assert bridge.accepted_spatial(record,tmp_path)
    paths[0].write_bytes(b'changed field')
    assert not bridge.accepted_spatial(record,tmp_path)
