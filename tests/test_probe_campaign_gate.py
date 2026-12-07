import copy
from src.convergence_rebuild_campaign import patient_resume_permitted


def test_control_probe_cannot_authorize_patient_time_resume():
    probe={'passed':True,'geometry':'control-tube','full_time_resume_permitted':True,
        'worker_result':{'geometry':'control-tube','completed_step':30,'checkpoint_signature':'current'}}
    assert not patient_resume_permitted(probe,'current')


def test_patient_full_resume_needs_current_short_segment_and_explicit_permission():
    probe={'passed':True,'geometry':'patient52','full_time_resume_permitted':True,
        'worker_result':{'geometry':'patient52','completed_step':30,'checkpoint_signature':'current'}}
    assert patient_resume_permitted(probe,'current')
    changed=copy.deepcopy(probe);changed['full_time_resume_permitted']=False
    assert not patient_resume_permitted(changed,'current')
    assert not patient_resume_permitted(probe,'old')
    changed=copy.deepcopy(probe);changed['worker_result']['completed_step']=25
    assert not patient_resume_permitted(changed,'current')
