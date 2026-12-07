import json
import os
from src import rebuild_evidence
from src.rebuild_evidence import summary


def test_running_partial_acceptance_is_not_displayed_as_complete(tmp_path):
    (tmp_path/'stepwise_progress.json').write_text(json.dumps({'state':'running','active_stage':'spatial'}))
    (tmp_path/'tube_balanced_P2_convergence.json').write_text(json.dumps({'state':'running','passed':True}))
    data=summary(tmp_path)
    assert not data['reported_tube_spatial_passed']
    assert not data['all_requested_work_complete']
    assert not data['runtime_promoted']


def test_completed_numerical_candidate_does_not_imply_Unity_promotion(tmp_path):
    (tmp_path/'stepwise_progress.json').write_text(json.dumps({'state':'audits_finished_pending_remaining_gates'}))
    (tmp_path/'patient52_P2_candidate_validation.json').write_text(json.dumps({'state':'complete','passed':True,'runtime_promoted':False}))
    data=summary(tmp_path)
    assert data['reported_ROM_static_and_five_cycle_passed']
    assert not data['runtime_promoted'] and not data['all_requested_work_complete']


def test_incomplete_status_write_cannot_be_reported_as_success(tmp_path):
    (tmp_path/'stepwise_progress.json').write_text('{')
    assert not summary(tmp_path)['all_requested_work_complete']


def test_global_fallback_success_is_not_reported_as_local_XPBD_success(tmp_path):
    (tmp_path/'stepwise_progress.json').write_text(json.dumps({'state':'running'}))
    (tmp_path/'patient_15_XPBD_acceleration.json').write_text(json.dumps({'linear_only':True,
        'local_acceleration':{'accuracy_gate_pass':False},'global_fallback_used':True,'accuracy_policy_passed':True}))
    control=summary(tmp_path)['linear_XPBD_controls'][0]
    assert control['combined_accuracy_policy_passed'] and control['global_FEM_equivalent_fallback_used']
    assert not control['local_XPBD_accuracy_passed'] and control['linear_only']


def test_missing_campaign_process_cannot_be_reported_as_running(tmp_path,monkeypatch):
    (tmp_path/'stepwise_progress.json').write_text(json.dumps({'state':'running','process_id':1234,'active_stage':'time_refinement'}))
    monkeypatch.setattr(rebuild_evidence,'process_running',lambda pid:False)
    result=summary(tmp_path)
    assert result['state']=='interrupted' and result['recorded_state']=='running'
    assert result['active_stage'] is None and result['last_active_stage']=='time_refinement'
    assert not result['all_requested_work_complete']


def test_liveness_check_recognizes_current_test_process():
    assert rebuild_evidence.process_running(os.getpid()) is True


def test_probe_progress_is_separate_from_interrupted_full_campaign(tmp_path,monkeypatch):
    (tmp_path/'stepwise_progress.json').write_text(json.dumps({'state':'interrupted'}))
    (tmp_path/'bounded_step_probe_latest.json').write_text(json.dumps({'state':'running','worker_pid':123,
        'phase':'step','last_worker_event':{'event':'operator_progress'}}))
    monkeypatch.setattr(rebuild_evidence,'process_running',lambda pid:True)
    result=summary(tmp_path)
    assert result['state']=='interrupted'
    assert result['active_probe_observation']['worker_observed_running']
    assert result['active_probe_observation']['event']=='operator_progress'
    assert not result['active_probe_observation']['full_time_resume_permitted']
