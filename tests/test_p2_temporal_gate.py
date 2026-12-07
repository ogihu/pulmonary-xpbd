import json
import numpy as np
import pytest
from src.p2_temporal_gate import decision
from src import p2_candidate_run as candidate
from src import p2_temporal_gate as temporal


@pytest.mark.parametrize('errors,norm,expected',[
    ([.005,.002],1.,True),([.02,.005],1.,False),
    ([.002,.005],1.,False),([.002,.002],1.,False),
    ([0.,0.],0.,False),([np.nan,.001],1.,False)])
def test_time_gate_requires_nontrivial_decreasing_subthreshold_changes(errors,norm,expected):
    assert decision(errors,norm)==expected


def test_failed_time_refinement_blocks_ROM_before_loading_training_data(tmp_path,monkeypatch):
    monkeypatch.setattr(candidate,'NEW',tmp_path)
    monkeypatch.setattr(candidate,'implementation_digest',lambda:'current')
    monkeypatch.setattr(candidate,'verify_time_convergence',lambda:{'passed':False,'state':'complete'})
    (tmp_path/'patient52_P2_spatial_convergence.json').write_text(json.dumps({'state':'complete','passed':True,'implementation_sha256':'current'}))
    result=candidate.run()
    assert result['state']=='blocked_by_time_convergence'
    assert not result['runtime_promoted']
    assert not (tmp_path/'patient52_P2_reduced_candidate.npz').exists()


def test_time_refinement_uses_common_physical_times_and_reuses_completed_evidence(tmp_path,monkeypatch):
    monkeypatch.setattr(temporal,'NEW',tmp_path)
    monkeypatch.setattr(temporal,'implementation_digest',lambda:'current')
    monkeypatch.setattr(temporal,'digest',lambda:'time-code')
    monkeypatch.setattr(temporal,'pressure_protocol',lambda t,kind:1+t)
    monkeypatch.setattr(temporal,'check_reference_solver_precision',lambda *args:{'passed':True})
    (tmp_path/'patient52_P2_spatial_convergence.json').write_text(json.dumps(
        {'state':'complete','passed':True,'implementation_sha256':'current','current_level':1,
         'cases':[{'pressure_cases':[{'pressure_mmhg':1.,'relative_volume_L2_change':.005}]}]}))
    np.savez(tmp_path/'patient52_P2_level1.npz',corner_rest=[],corner_tets=[],corner_faces=[],corner_fixed=[],
        pressures=[1.],displacements=np.zeros((1,1,3)))
    class Backend:
        def mass_action(self,field,density=1.):return field.copy()
    class Reference:
        calls=0
        def __init__(self,*args,dt):
            self.dt=dt;self.free=np.arange(3);self.full=np.zeros((1,3))
            self.u=np.zeros(3);self.v=np.zeros(3);self.backend=Backend();self.index=0
        def advance(self,pressure):
            Reference.calls+=1;self.index+=1
            self.u[:]=self.index*self.dt+self.dt
            return {'minimum_quadrature_jacobian':1.}
    monkeypatch.setattr(temporal,'QuadraticDynamic',Reference)
    result=temporal.run()
    assert result['passed'] and Reference.calls==1680
    coarse=np.load(tmp_path/'patient52_P2_time_240.npy')
    fine=np.load(tmp_path/'patient52_P2_time_960.npy')
    np.testing.assert_allclose(coarse-fine,1/240-1/960,atol=1e-15)
    assert temporal.run()==result and Reference.calls==1680


@pytest.mark.parametrize('deformed,moving,pressure',[(True,False,0.),(False,True,0.),(False,False,1.)])
def test_rest_shortcut_never_skips_deformation_velocity_or_pressure(deformed,moving,pressure):
    from types import SimpleNamespace
    calls=[]
    r=SimpleNamespace(u=np.array([1e-20 if deformed else 0.]),v=np.array([1e-20 if moving else 0.]),
        advance=lambda p:calls.append(p) or {'computed':True})
    assert temporal.advance_pressure_only_reference(r,pressure)['computed']
    assert calls==[pressure]


def test_exact_rest_shortcut_preserves_subsequent_full_FEM_dynamics():
    from src.p2_dynamic import QuadraticDynamic
    from src.balanced_tube_mesh import mesh
    full=QuadraticDynamic(*mesh(1,1,2),dt=1/480)
    optimized=QuadraticDynamic(*mesh(1,1,2),dt=1/480)
    for pressure in (0.,0.,200.,700.,300.,0.):
        full.advance(pressure);record=temporal.advance_pressure_only_reference(optimized,pressure)
        np.testing.assert_allclose(optimized.u,full.u,rtol=1e-12,atol=1e-18)
        np.testing.assert_allclose(optimized.v,full.v,rtol=1e-12,atol=1e-18)
        if pressure!=0:assert not record.get('exact_unloaded_rest_solution',False)


@pytest.mark.parametrize('change,passed',[(.0099727,True),(.02,False)])
def test_reference_polish_checks_force_precision_without_relaxing_spatial_gate(change,passed):
    from src.p2_dynamic import QuadraticDynamic
    from src.balanced_tube_mesh import mesh
    reference=QuadraticDynamic(*mesh(1,1,2))
    original,_=reference.solve(133.322368)
    original*=1+1e-6
    saved=original.copy();result=temporal.check_reference_solver_precision(reference,original,133.322368,change)
    assert result['passed']==passed
    assert result['relative_force_residual']<=1e-10 or result['absolute_force_residual_N']<=1e-12
    assert result['computed_field_refinement_triangle_bound']>=change
    assert not result['continuum_error_bound_claimed']
    np.testing.assert_array_equal(original,saved)
    assert not np.any(reference.u) and not np.any(reference.v)
