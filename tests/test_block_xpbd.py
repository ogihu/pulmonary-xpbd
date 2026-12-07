import numpy as np
from src.verified_linear import prepare,reference_solve,implicit_step
from src.block_xpbd import implicit_step_block
from src.geometry_load_audit import boundary_quality
from src.coupled_xpbd import CoupledLinearXPBD


def test_joint_projection_is_exact_for_single_element_with_fixed_dofs():
    rest=np.array([[0.,0,0],[.01,0,0],[0,.01,0],[0,0,.01]])
    fixed=np.zeros_like(rest,dtype=bool);fixed[0]=True;fixed[:,2]=True
    system=prepare(rest,np.array([[0,1,2,3]]),206000,.45,1000,fixed)
    force=np.zeros_like(rest);force[1]=[.01,.007,.02];dt=.001
    expected=reference_solve(system,force,dt=dt)
    block,_=implicit_step_block(system,np.zeros_like(rest),np.zeros_like(rest),force,dt,1)
    scalar,_=implicit_step(system,np.zeros_like(rest),np.zeros_like(rest),force,dt,1)
    assert np.linalg.norm(block-expected)/np.linalg.norm(expected)<1e-11
    assert np.linalg.norm(block-expected)<np.linalg.norm(scalar-expected)
    assert np.all(block[fixed]==0)


def test_pressure_holes_on_free_nodes_are_detected():
    faces=np.array([[0,1,2]])
    assert boundary_quality(faces,np.ones(3,dtype=bool))['open_rims_only_on_fully_fixed_nodes']
    assert not boundary_quality(faces,np.array([True,True,False]))['open_rims_only_on_fully_fixed_nodes']


def test_coupled_solution_satisfies_xpbd_kkt_and_same_fem():
    rest=np.array([[0.,0,0],[.01,0,0],[0,.01,0],[0,0,.01]])
    fixed=np.zeros_like(rest,dtype=bool);fixed[0]=True;fixed[:,2]=True
    system=prepare(rest,np.array([[0,1,2,3]]),206000,.45,1000,fixed)
    force=np.zeros_like(rest);force[1,:2]=[.01,.007];dt=.001
    solver=CoupledLinearXPBD(system,dt,rtol=1e-11)
    actual,_=solver.step(np.zeros_like(rest),np.zeros_like(rest),force)
    expected=reference_solve(system,force,dt=dt)
    assert np.linalg.norm(actual-expected)/np.linalg.norm(expected)<1e-9
    predictor=dt*dt*system.inverse_mass*force.ravel()
    kkt=solver.kkt_residuals(actual,predictor)
    assert kkt['constraint_absolute']<1e-12
    assert kkt['stationarity_relative']<1e-9


def test_verified_route_does_not_accept_empirical_energy_rescaling():
    import pytest
    from src.continuum_xpbd import run_continuum_xpbd
    with pytest.raises(ValueError,match='already contains stiffness'):
        run_continuum_xpbd(None,206,20,None,constitutive='verified_linear',energy_compliance=1.55)
