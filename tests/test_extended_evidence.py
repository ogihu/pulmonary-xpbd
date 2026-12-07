import pytest
from src import extended_evidence as gates


def valid_report(monkeypatch):
    monkeypatch.setattr(gates,'reference_current',lambda report:True)
    monkeypatch.setattr(gates,'physics_recipe_digest',lambda:'physics')
    return {'state':'complete','passed':True,'patient_id':15,'seconds':5,'steps':1200,'dt_seconds':1/240,
        'full_state_reset_between_cycles':False,'physics_recipe_sha256':'physics','relative_trajectory_l2':.001,
        'peak_error_over_peak_reference':.002,'minimum_FEM_jacobian':.9,
        'cycles_report':[{'cycle':i,'relative_trajectory_l2':.001} for i in range(1,6)]}


@pytest.mark.parametrize('key,value',[('steps',240),('seconds',1),('full_state_reset_between_cycles',True),
    ('relative_trajectory_l2',float('nan')),('minimum_FEM_jacobian',0.),('physics_recipe_sha256','old')])
def test_pass_flag_cannot_mask_incomplete_or_invalid_run(monkeypatch,key,value):
    report=valid_report(monkeypatch)
    assert gates.repeated_reference_valid(report,15)
    report[key]=value
    assert not gates.repeated_reference_valid(report,15)


def test_good_average_cannot_hide_one_failed_cycle(monkeypatch):
    report=valid_report(monkeypatch);report['cycles_report'][3]['relative_trajectory_l2']=.011
    assert not gates.repeated_reference_valid(report,15)


def test_duplicate_cycle_cannot_replace_missing_cycle(monkeypatch):
    report=valid_report(monkeypatch);report['cycles_report'][4]['cycle']=4
    assert not gates.repeated_reference_valid(report,15)
