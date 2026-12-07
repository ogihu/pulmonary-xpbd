import numpy as np
from src.verified_linear import prepare,project,reference_solve
from src.accelerated_xpbd import sweep,solve
from tests.test_verified_linear import cube


def test_continuation_retains_identical_scalar_XPBD_iterations():
    p,t,fixed=cube();system=prepare(p,t,206000.,.45,1000.,fixed);rng=np.random.default_rng(751)
    predicted=rng.normal(size=p.size)*.001;predicted[~system.free]=0;dt=1/240
    expected=project(predicted.copy(),system.dofs,system.rows,system.inverse_mass,dt,20)
    actual=predicted.copy();multipliers=np.zeros((len(t),6))
    sweep(actual,multipliers,system.dofs,system.rows,system.inverse_mass,dt,7,0)
    sweep(actual,multipliers,system.dofs,system.rows,system.inverse_mass,dt,13,7)
    np.testing.assert_array_equal(actual,expected)


def test_acceleration_reaches_same_implicit_FEM_without_retuning():
    p,t,fixed=cube();system=prepare(p,t,206000.,.45,1000.,fixed);dt=1/240
    force=np.zeros_like(p);force[p[:,0]>.009,0]=.001
    predicted=dt**2*system.inverse_mass*force.ravel();expected=reference_solve(system,force,dt=dt)
    actual,report=solve(system,predicted,dt,rtol=1e-8,max_sweeps=3000,depth=6)
    assert report['converged']
    assert np.linalg.norm(actual-expected.ravel())/np.linalg.norm(expected)<1e-6
