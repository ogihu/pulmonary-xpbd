import os
import numpy as np
from src.bounded_process import budget_reason,memory_sample,GIB
from src.p2_step_probe import NewtonObserver,OperatorTimings,write
from src.p2_dynamic import QuadraticDynamic
from src.balanced_tube_mesh import mesh


def test_only_exact_rest_can_cross_a_preconditioner_signature_change():
    from src.p2_step_probe import analytical_rest_checkpoint,reference_record_current
    assert reference_record_current({'passed':True,'implementation_sha256':'old'},'new','old')
    assert not reference_record_current({'passed':True,'implementation_sha256':'other'},'new','old')
    assert not reference_record_current({'passed':False,'implementation_sha256':'old'},'new','old')
    assert analytical_rest_checkpoint(24,np.zeros(4),np.zeros(4))
    assert not analytical_rest_checkpoint(25,np.zeros(4),np.zeros(4))
    assert not analytical_rest_checkpoint(24,np.array([0.,1e-16]),np.zeros(2))


def test_resource_limits_are_independent_of_newton_callbacks():
    limits=dict(elapsed=1.,limit_seconds=2.,private_limit=10,working_limit=8,reserve=2)
    normal={'private_bytes':5,'working_bytes':4,'system_available_bytes':3}
    assert budget_reason(normal,**limits) is None
    assert budget_reason(dict(normal,private_bytes=11),**limits)=='private_memory_budget'
    assert budget_reason(dict(normal,working_bytes=9),**limits)=='working_memory_budget'
    assert budget_reason(dict(normal,system_available_bytes=1),**limits)=='system_memory_reserve'
    limits['elapsed']=3
    assert budget_reason(normal,**limits)=='wall_time_budget'


def test_newton_observer_records_real_iterations_without_changing_solution():
    original=QuadraticDynamic(*mesh(1,1,2));observed=QuadraticDynamic(*mesh(1,1,2));events=[]
    timings=OperatorTimings();timings.attach(observed)
    expected=original.advance(27.7754933333333)
    with NewtonObserver(QuadraticDynamic.advance,events.append):actual=observed.advance(27.7754933333333)
    np.testing.assert_array_equal(original.u,observed.u);np.testing.assert_array_equal(original.v,observed.v)
    assert actual['newton_iterations']==expected['newton_iterations']
    assert sum(r['event']=='newton_residual' for r in events)==actual['newton_iterations']+1
    assert any(r['event']=='linear_solve_begin' for r in events)
    assert timings.values['preconditioner']['calls']>0 and timings.values['tangent']['calls']>0


def test_windows_memory_read_is_read_only_and_returns_real_usage():
    sample=memory_sample(os.getpid())
    assert sample['working_bytes']>0 and sample['private_bytes']>0
    assert sample['peak_working_bytes']>=sample['working_bytes']
    assert sample['system_available_bytes']>0


def test_status_replace_retries_transient_Windows_reader_lock(tmp_path,monkeypatch):
    from pathlib import Path
    import json
    from src import p2_step_probe
    original=Path.replace;calls=[]
    def replace(path,target):
        calls.append(1)
        if len(calls)<3:raise PermissionError('simulated Windows reader')
        return original(path,target)
    monkeypatch.setattr(Path,'replace',replace);monkeypatch.setattr(p2_step_probe.time,'sleep',lambda seconds:None)
    output=tmp_path/'report.json';write(output,{'state':'running'})
    assert json.loads(output.read_text())=={'state':'running'} and len(calls)==3
