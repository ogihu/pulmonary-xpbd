import numpy as np
from src.nonlinear_reduced import polynomial_model,evaluate,full_energy_gradient,step
from src.vtk_loader import MMHG_TO_PA
from src.xpbd_solver import _add_pressure_forces


def test_stvk_projection_energy_gradient_and_current_pressure_are_exact():
    rest=np.array([[0.,0,0],[.01,0,0],[0,.01,0],[0,0,.01]])
    tets=np.array([[0,1,2,3]]);faces=np.array([[1,2,3]])
    shapes=np.random.default_rng(17).normal(size=(12,3))*.01
    model=polynomial_model(rest,tets,shapes,206000,.45,faces,1000)
    q=np.array([.02,-.01,.03]);points=rest+(shapes@q).reshape(-1,3)
    exact,g,j=full_energy_gradient(rest,tets,points,206000,.45)
    energy,grad,hess,pressure,tangent=evaluate(q,model)
    assert np.isclose(energy,exact,rtol=1e-11)
    np.testing.assert_allclose(grad,shapes.T@g.ravel(),rtol=1e-10,atol=1e-13)
    force=np.zeros_like(rest);_add_pressure_forces(points,faces,1000,-1.,force)
    np.testing.assert_allclose(pressure,shapes.T@force.ravel(),rtol=1e-10,atol=1e-13)
    eps=1e-6
    for k in range(3):
        delta=np.eye(3)[k]*eps
        np.testing.assert_allclose((evaluate(q+delta,model)[1]-evaluate(q-delta,model)[1])/(2*eps),hess[:,k],rtol=1e-7,atol=1e-10)
        np.testing.assert_allclose((evaluate(q+delta,model)[3]-evaluate(q-delta,model)[3])/(2*eps),tangent[:,k],rtol=1e-7,atol=1e-10)


def test_stvk_energy_is_zero_under_large_rigid_rotation():
    rest=np.array([[0.,0,0],[.01,0,0],[0,.01,0],[0,0,.01]])
    angle=1.2;r=np.array([[np.cos(angle),-np.sin(angle),0],[np.sin(angle),np.cos(angle),0],[0,0,1]])
    energy,gradient,j=full_energy_gradient(rest,np.array([[0,1,2,3]]),rest@r.T,206000,.45)
    assert abs(energy)<1e-25 and np.linalg.norm(gradient)<1e-13
    np.testing.assert_allclose(j,1,atol=1e-14)


def test_full_space_follower_tangent_matches_finite_difference():
    from src.nonlinear_tangent import prepare_state,action
    rest=np.array([[0.,0,0],[.01,0,0],[0,.01,0],[0,0,.01]])
    tets=np.array([[0,1,2,3]]);faces=np.array([[1,2,3]])
    points=rest*1.03;direction=np.random.default_rng(7).normal(size=rest.shape)*.001
    state=prepare_state(rest,tets,points,206000,.45)
    exact=action(tets,faces,points,direction,state,1000)
    def force(value):
        _,internal,_=full_energy_gradient(rest,tets,value,206000,.45)
        external=np.zeros_like(rest);_add_pressure_forces(value,faces,1000,-1.,external)
        return internal-external
    finite=(force(points+1e-5*direction)-force(points-1e-5*direction))/(2e-5)
    np.testing.assert_allclose(exact,finite,rtol=1e-7,atol=1e-10)


def test_nonlinear_implicit_step_matches_independent_full_space_root():
    from scipy.optimize import root
    rest=np.array([[0.,0,0],[.01,0,0],[0,.01,0],[0,0,.01]])
    tets=np.array([[0,1,2,3]]);faces=np.array([[1,2,3]])
    shapes=np.zeros((12,3));shapes[9:12]=np.eye(3)
    model=polynomial_model(rest,tets,shapes,206000,.45,faces,1000)
    dt=.01;actual,_,_=step(np.zeros(3),np.zeros(3),1.,model,dt,5.)
    def equation(q):
        points=rest+(shapes@q).reshape(-1,3)
        _,internal,_=full_energy_gradient(rest,tets,points,206000,.45)
        external=np.zeros_like(rest);_add_pressure_forces(points,faces,1000,-1.,external)
        return q+dt**2*(internal-external)[3]
    reference=root(equation,np.zeros(3),tol=1e-11)
    assert reference.success
    np.testing.assert_allclose(actual,reference.x,rtol=1e-9,atol=1e-14)
