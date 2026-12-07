import hashlib,json
from src import finalize_extended as publication


def fixture(tmp_path,monkeypatch):
    out=tmp_path/'out';ext=tmp_path/'ext';out.mkdir();ext.mkdir()
    monkeypatch.setattr(publication,'OUT',out);monkeypatch.setattr(publication,'EXT',ext)
    monkeypatch.setattr(publication,'reference_current',lambda report:True)
    monkeypatch.setattr(publication,'repeated_reference_valid',lambda report,patient:report.get('passed') is True)
    model=out/'patient_42_nonlinear_enriched_model.npz';model.write_bytes(b'verified model')
    digest=hashlib.sha256(model.read_bytes()).hexdigest()
    first={'passed':True,'steps':240,'seconds':1,'model_sha256':digest}
    cycles={'passed':True,'model_sha256':digest}
    (ext/'patient_42_cycles5_first_cycle_verified.json').write_text(json.dumps(first))
    (ext/'patient_42_cycles5_dt240_level0_gpu_gpu_amg.json').write_text(json.dumps(cycles))
    old=out/'patient_42_nonlinear_transient.json';old.write_text('{"old_bound":true}')
    calls=[];monkeypatch.setattr(publication.subprocess,'run',lambda *a,**kw:calls.append(a))
    return out,ext,first,calls


def test_new_exact_evidence_reaches_canonical_runtime_record(tmp_path,monkeypatch):
    out,_,_,calls=fixture(tmp_path,monkeypatch)
    assert publication.publish_repeated_dynamic(42)
    active=json.loads((out/'patient_42_nonlinear_transient.json').read_text())
    assert active['error_metric']=='exact_trajectory_comparison'
    assert active['extended_five_cycle_source'].endswith('gpu_gpu_amg.json')
    assert json.loads((out/'patient_42_pre_extended_nonlinear_transient.json').read_text())=={'old_bound':True}
    assert len(calls)==1 and calls[0][0][-1]=='42'


def test_changed_model_does_not_receive_old_exact_validation(tmp_path,monkeypatch):
    out,_,_,calls=fixture(tmp_path,monkeypatch)
    (out/'patient_42_nonlinear_enriched_model.npz').write_bytes(b'changed model')
    assert not publication.publish_repeated_dynamic(42)
    assert not calls
    assert json.loads((out/'patient_42_nonlinear_transient.json').read_text())=={'old_bound':True}
