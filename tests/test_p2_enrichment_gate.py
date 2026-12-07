import json
import hashlib
import pytest
from src import p2_candidate_run as candidate


def test_failed_spatial_reference_cannot_generate_or_publish_a_ROM(tmp_path,monkeypatch):
    monkeypatch.setattr(candidate,'NEW',tmp_path)
    (tmp_path/'patient52_P2_spatial_convergence.json').write_text(json.dumps({'passed':False}))
    result=candidate.run()
    assert result['state']=='blocked_by_spatial_convergence'
    assert not result['runtime_promoted']
    assert not (tmp_path/'patient52_P2_reduced_candidate.npz').exists()


def test_stale_spatial_reference_cannot_generate_a_ROM(tmp_path,monkeypatch):
    monkeypatch.setattr(candidate,'NEW',tmp_path);monkeypatch.setattr(candidate,'implementation_digest',lambda:'current')
    (tmp_path/'patient52_P2_spatial_convergence.json').write_text(json.dumps({'passed':True,'implementation_sha256':'old'}))
    assert candidate.run()['state']=='blocked_by_spatial_convergence'


@pytest.mark.parametrize('cycles',[0,4])
def test_short_or_empty_run_cannot_be_certified(cycles):
    with pytest.raises(ValueError,match='five continuous cycles'):candidate.run(cycles=cycles)


def test_running_spatial_record_cannot_start_time_or_ROM_validation(tmp_path,monkeypatch):
    monkeypatch.setattr(candidate,'NEW',tmp_path);monkeypatch.setattr(candidate,'implementation_digest',lambda:'current')
    (tmp_path/'patient52_P2_spatial_convergence.json').write_text(json.dumps({'state':'running','passed':True,'implementation_sha256':'current'}))
    monkeypatch.setattr(candidate,'verify_time_convergence',lambda:pytest.fail('Incomplete spatial record used'))
    assert candidate.run()['state']=='blocked_by_spatial_convergence'


@pytest.mark.parametrize('mismatch',['source','implementation'])
def test_unrelated_time_reference_cannot_train_ROM(tmp_path,monkeypatch,mismatch):
    monkeypatch.setattr(candidate,'NEW',tmp_path);monkeypatch.setattr(candidate,'implementation_digest',lambda:'current')
    monkeypatch.setattr(candidate,'temporal_digest',lambda:'current-time')
    (tmp_path/'patient52_P2_spatial_convergence.json').write_text(json.dumps({'state':'complete','passed':True,'implementation_sha256':'current','current_level':1}))
    artifact=tmp_path/'patient52_P2_level1.npz';artifact.write_bytes(b'not training data: gate must run before loading')
    temporal={'state':'complete','passed':True,'source_reference_sha256':hashlib.sha256(artifact.read_bytes()).hexdigest(),'implementation_sha256':'current-time'}
    temporal['source_reference_sha256' if mismatch=='source' else 'implementation_sha256']='different'
    monkeypatch.setattr(candidate,'verify_time_convergence',lambda:temporal)
    assert candidate.run()['state']=='blocked_by_time_reference_mismatch'
    assert not (tmp_path/'patient52_P2_reduced_candidate.npz').exists()
