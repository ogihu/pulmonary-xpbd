import numpy as np
import pytest
from scipy.optimize import root
from src.p2_fem import QuadraticStVK
from src.p2_reduced import mass_orthogonal_basis,polynomial
from src.p2_dynamic import QuadraticDynamic
from src.nonlinear_reduced import evaluate
from tests.test_p2_fem import geometry
from src.balanced_tube_mesh import mesh


def test_projected_energy_gradient_and_tangent_are_full_P2_projections():
    p,t,f=geometry();fixed=np.array([True,False,False,False,False]);b=QuadraticStVK(p,t,f,fixed);rng=np.random.default_rng(71)
    vectors=[]
    for _ in range(3):
        value=rng.normal(size=b.rest.shape);value[b.fixed]=0;vectors.append(value)
    phi=mass_orthogonal_basis(b,vectors);model=polynomial(b,phi)
    q=rng.normal(size=3)*1e-7;v=rng.normal(size=3)*1e-7;scale=.7
    e,g,h,force,pt=evaluate(q,model);ef,gf,_=b.evaluate((phi@q).reshape(-1,3),1333.22368*scale)
    np.testing.assert_allclose(e,ef,rtol=1e-9,atol=1e-18)
    np.testing.assert_allclose(g-scale*force,phi.T@gf.ravel(),rtol=1e-9,atol=1e-10)
    expected=phi.T@b.tangent((phi@v).reshape(-1,3)).ravel()
    np.testing.assert_allclose((h-scale*pt)@v,expected,rtol=1e-9,atol=1e-10)


def test_full_P2_dynamic_step_satisfies_consistent_mass_equilibrium():
    p,t,f=geometry();reference=QuadraticDynamic(p,t,f,np.array([True,True,True,True,False]))
    reference.v[:]=np.linspace(-1e-4,1e-4,len(reference.v));velocity=np.zeros_like(reference.full);velocity.ravel()[reference.free]=reference.v
    result=reference.advance(1000.);u=reference.displacement();b=reference.backend
    _,g,_=b.evaluate(u,1000.)
    inertia=b.mass_action(u-np.exp(-5*reference.dt)*reference.dt*velocity)/reference.dt**2
    residual=(g+inertia).ravel()[reference.free]
    assert np.linalg.norm(residual)<1e-8
    assert result['relative_force_residual']<1e-7
    scale=np.linalg.norm(inertia.ravel()[reference.free])+np.linalg.norm(b.external.ravel()[reference.free])
    np.testing.assert_allclose(result['relative_force_residual'],np.linalg.norm(residual)/max(scale,1e-8),rtol=1e-8,atol=1e-15)


@pytest.mark.parametrize('hz',[240,480,960])
def test_dynamic_step_matches_independent_root_solve_at_each_refinement(hz):
    p,t,f=geometry();reference=QuadraticDynamic(p,t,f,np.array([True,True,True,True,False]),dt=1/hz)
    b=reference.backend;free=reference.free
    velocity=np.zeros_like(reference.full);velocity.ravel()[free]=np.linspace(-1e-4,1e-4,len(free))
    reference.v=velocity.ravel()[free].copy()
    predictor=np.exp(-5/hz)*velocity/hz
    def residual(value):
        field=np.zeros_like(reference.full);field.ravel()[free]=value
        _,g,_=b.evaluate(field,200.)
        return (g+b.mass_action(field-predictor)*hz**2).ravel()[free]
    independent=root(residual,np.zeros(len(free)),method='hybr',options={'xtol':1e-10})
    assert np.linalg.norm(residual(independent.x))<1e-9
    reference.advance(200.)
    np.testing.assert_allclose(reference.u,independent.x,rtol=1e-6,atol=1e-13)


@pytest.mark.parametrize('hz',[240,480,960])
def test_loading_and_zero_pressure_release_converge_without_relaxing_force_tolerance(hz):
    reference=QuadraticDynamic(*mesh(1,1,2),dt=1/hz)
    for pressure in (200.,700.,300.,0.):
        result=reference.advance(pressure)
        assert result['relative_force_residual']<=1e-7 or result['absolute_force_residual_N']<=1e-12
        assert result['minimum_quadrature_jacobian']>0
