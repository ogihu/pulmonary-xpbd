"""An old successful report must not validate changed or disconnected code."""
from src import project


def setup_status(tmp_path,monkeypatch):
    source=tmp_path/'source.cs';destination=tmp_path/'runtime.cs'
    source.write_text('original');destination.write_text('original')
    reports={
        'pipeline_status.json':{'python_tests':'passed','input_sha256':{'source.cs':project.sha(source)}},
        'unity_build_receipt.json':{'passed':True,'input_sha256':{'runtime.cs':'current'}},
        'runtime_smoke_check.json':{'initialized':True,'physics_advanced':True,'measured_PAP_loaded':True}}
    reports['paired_inflation_validation.json']={'numerical_equilibrium_passed':True}
    reports['population_profile.json']={'cohort_n':60,'available_n':60}
    binary=tmp_path/'Assets'/'StreamingAssets'/'Models'/'PatientRuntime.bytes'
    binary.parent.mkdir(parents=True);binary.write_bytes(b'operator')
    reports['patient_unity_agreement.json']={'passed':True,'problem_sha256':'matched',
        'relative_displacement_error':1e-12,'steps':3,'includes_nodal_force':True}
    reports['patient_runtime_export.json']={'problem_contract':{'problem_sha256':'matched'},'binary_sha256':project.sha(binary)}
    reports['matched_problem_audit.json']={'passed':True}
    reduced=binary.with_name('PatientReduced.bytes');reduced.write_bytes(b'reduced')
    reports['patient_09_3d_reduced.json']={'passed':True,'problem_contract':{'problem_sha256':'3d'},'binary_sha256':project.sha(reduced)}
    reports['patient_reduced_agreement.json']={'passed':True,'relative_trace_error':1e-14,'steps':240,'all_nodes_Z_fixed':False,'problem_sha256':'3d'}
    reports['patient_reduced_render.json']={}
    reports['runtime_render_performance.json']={}
    for name in ('tube_same_mesh_verification.json','tissue_xpbd_material_verification.json','unity_python_agreement.json'):
        reports[name]={'passed':True}
    monkeypatch.setattr(project,'ROOT',tmp_path);monkeypatch.setattr(project,'OUT',tmp_path)
    monkeypatch.setattr(project,'TARGET',tmp_path)
    monkeypatch.setattr(project,'read',lambda name:reports[name])
    monkeypatch.setattr(project,'assets',lambda:[(source,destination)])
    monkeypatch.setattr(project,'unity_inputs',lambda:{'runtime.cs':'current'})
    return source,destination,reports


def test_code_changes_invalidate_old_success(tmp_path,monkeypatch):
    source,_,_=setup_status(tmp_path,monkeypatch)
    assert project.check_status()['verified_workflow_current']
    source.write_text('changed')
    assert not project.check_status()['verified_workflow_current']


def test_failed_numerical_report_cannot_pass_status(tmp_path,monkeypatch):
    _,_,reports=setup_status(tmp_path,monkeypatch)
    reports['tube_same_mesh_verification.json']['passed']=False
    assert not project.check_status()['verified_workflow_current']


def test_mismatched_patient_operator_cannot_pass_status(tmp_path,monkeypatch):
    _,_,reports=setup_status(tmp_path,monkeypatch)
    reports['patient_unity_agreement.json']['problem_sha256']='different'
    assert not project.check_status()['verified_workflow_current']


def test_nonfinite_patient_error_cannot_pass_status(tmp_path,monkeypatch):
    _,_,reports=setup_status(tmp_path,monkeypatch)
    reports['patient_unity_agreement.json']['relative_displacement_error']=float('nan')
    assert not project.check_status()['verified_workflow_current']


def test_patient_binary_change_cannot_reuse_old_comparison(tmp_path,monkeypatch):
    setup_status(tmp_path,monkeypatch)
    (tmp_path/'Assets'/'StreamingAssets'/'Models'/'PatientRuntime.bytes').write_bytes(b'changed')
    assert not project.check_status()['verified_workflow_current']


def test_failed_shared_problem_audit_cannot_pass_status(tmp_path,monkeypatch):
    _,_,reports=setup_status(tmp_path,monkeypatch)
    reports['matched_problem_audit.json']['passed']=False
    assert not project.check_status()['verified_workflow_current']
