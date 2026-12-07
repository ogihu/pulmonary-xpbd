import numpy as np
import pytest
from src import full_time_convergence as study


def fixtures(monkeypatch):
    monkeypatch.setattr(study,'reference_current',lambda report:True)
    data=[dict(rest=np.zeros((4,3)),tets=np.array([[0,1,2,3]]),faces=np.array([[0,1,2]]),
        fixed=np.array([True,False,False,False]),mass=np.ones(4),signature=np.array('same')) for _ in range(3)]
    reports=[dict(state='complete',passed=True,dt_seconds=1/hz,signature='same',pressure_increment_mmhg=[0,10]) for hz in (240,480,960)]
    return data,reports


@pytest.mark.parametrize('key',['rest','faces','fixed','mass'])
def test_time_study_rejects_changed_problem(monkeypatch,key):
    data,reports=fixtures(monkeypatch);study.ensure_matching_conditions(data,reports)
    data[1][key]=data[1][key].copy();data[1][key].flat[0]=1 if key!='mass' else 2
    if key=='fixed':data[1][key].flat[0]=False
    with pytest.raises(RuntimeError,match='differ'):study.ensure_matching_conditions(data,reports)


def test_time_study_rejects_changed_pressure(monkeypatch):
    data,reports=fixtures(monkeypatch);reports[2]['pressure_increment_mmhg']=[0,20]
    with pytest.raises(RuntimeError,match='physics differ'):study.ensure_matching_conditions(data,reports)


def test_time_study_rejects_other_fields_receipt(monkeypatch):
    data,reports=fixtures(monkeypatch);reports[2]['signature']='other'
    with pytest.raises(RuntimeError,match='mismatched'):study.ensure_matching_conditions(data,reports)
