import json,sys
import pytest
from src import project
from src.campaign_lock import exclusive_campaign


def test_entrypoint_does_not_duplicate_active_campaign(tmp_path,monkeypatch,capsys):
    monkeypatch.setattr(project,'OUT',tmp_path/'verified')
    monkeypatch.setattr(sys,'argv',['project','convergence'])
    monkeypatch.setattr(project,'check_status',lambda:{'new_reference_verification':{'state':'running'}})
    monkeypatch.setattr(project,'run',lambda *args:pytest.fail('Duplicate campaign launched'))
    with exclusive_campaign(tmp_path/'10_extended_verification'/'extended_campaign.lock'):
        assert project.main()==0
    assert '중복 실행하지 않고' in capsys.readouterr().out


@pytest.mark.parametrize('passed,expected',[(True,0),(False,1)])
def test_entrypoint_runs_new_campaign_and_reports_numerical_failure(tmp_path,monkeypatch,passed,expected):
    monkeypatch.setattr(project,'OUT',tmp_path/'verified');monkeypatch.setattr(sys,'argv',['project','convergence'])
    calls=[]
    def run(module):
        calls.append(module);folder=tmp_path/'11_convergence_rebuild';folder.mkdir()
        (folder/'stepwise_progress.json').write_text(json.dumps({'all_numerical_stages_passed':passed,'runtime_promoted':False}))
    monkeypatch.setattr(project,'run',run)
    assert project.main()==expected
    assert calls==['src.convergence_rebuild_campaign']
