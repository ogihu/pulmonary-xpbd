import numpy as np
from src.fast_fem_kernels import FastStVK
from src.nonlinear_reduced import full_energy_gradient
from src.nonlinear_tangent import prepare_state,action
from src.xpbd_solver import _add_pressure_forces


def test_fused_backend_matches_independent_numpy_and_finite_difference():
    rest=np.array([[0.,0,0],[.01,0,0],[0,.01,0],[0,0,.01],[.01,.01,.01]])
    tets=np.array([[0,1,2,3],[1,2,3,4]]);faces=np.array([[1,2,3],[1,3,4]])
    rng=np.random.default_rng(92);u=rng.normal(size=rest.shape)*.0001;v=rng.normal(size=rest.shape)*.001
    backend=FastStVK(rest,tets,faces);energy,g,j=backend.evaluate(u,1300.)
    expected,internal,jac=full_energy_gradient(rest,tets,rest+u,206000.,.45);external=np.zeros_like(rest);_add_pressure_forces(rest+u,faces,1300.,-1.,external)
    np.testing.assert_allclose(energy,expected,rtol=1e-12);np.testing.assert_allclose(g,internal-external,rtol=1e-11,atol=1e-13);np.testing.assert_allclose(j,jac,rtol=1e-13)
    exact=action(tets,faces,rest+u,v,prepare_state(rest,tets,rest+u,206000.,.45),1300.)
    np.testing.assert_allclose(backend.tangent(v),exact,rtol=1e-12,atol=1e-12)
    plus=backend.evaluate(u+1e-5*v,1300.)[1].copy();minus=backend.evaluate(u-1e-5*v,1300.)[1].copy()
    np.testing.assert_allclose((plus-minus)/2e-5,exact,rtol=1e-7,atol=1e-10)


def test_rigid_rotation_has_zero_internal_energy_and_force():
    rest=np.array([[0.,0,0],[.01,0,0],[0,.01,0],[0,0,.01]]);r=np.array([[0.,-1,0],[1,0,0],[0,0,1.]])
    backend=FastStVK(rest,np.array([[0,1,2,3]]),np.empty((0,3),dtype=int));energy,g,j=backend.evaluate(rest@r.T-rest,0.)
    assert abs(energy)<1e-23 and np.linalg.norm(g)<1e-12
    np.testing.assert_allclose(j,1,atol=1e-14)
