import numpy as np
from src.wedge_reference import prepare_wedges
from src.verified_linear import internal_force,implicit_step,reference_solve,residual
from src.pressure_reference_audit import pressure_diagnostics


def wedge():
    rest=np.array([[0,0,0],[1,0,0],[0,1,0],[0,0,1],[1,0,1],[0,1,1]],dtype=float)*.01
    fixed=np.zeros_like(rest,dtype=bool);fixed[:3]=True
    return prepare_wedges(rest,np.array([[0,1,2,3,4,5]]),206000,.45,1000,fixed)


def test_wedge_volume_and_affine_energy():
    s=wedge()
    assert np.isclose(s.volumes.sum(),.5e-6)
    u=np.zeros_like(s.rest);u[:,0]=s.rest[:,0]*.01
    energy=.5*np.sum(np.einsum('nci,ni->nc',s.rows,u.ravel()[s.dofs])**2)
    mu=206000/(2*1.45);lam=206000*.45/(1.45*.1)
    assert np.isclose(energy,(mu+.5*lam)*.01**2*.5e-6)
    assert np.max(np.abs(internal_force(np.tile([.01,.02,.03],6),s.dofs,s.rows)))<1e-10


def test_wedge_xpbd_matches_same_element_implicit_fem():
    s=wedge();force=np.zeros_like(s.rest);force[3:,0]=.01
    expected=reference_solve(s,force,dt=1e-4)
    actual,_=implicit_step(s,np.zeros_like(force),np.zeros_like(force),force,1e-4,400,.99)
    assert np.linalg.norm(actual-expected)/np.linalg.norm(expected)<1e-7
    assert residual(s,reference_solve(s,force),force)<1e-10


def test_pressure_intercept_and_unseen_condition():
    shape=np.array([1.,2.,3.])
    record=pressure_diagnostics([(p-10)*shape for p in (20,30,35)])
    assert abs(record['effective_zero_pressure_intercept_mmhg']-10)<1e-12
    assert record['held_out_linear_prediction_relative_error']<1e-12
