from math import factorial
from itertools import product
import numpy as np
from src.p2_elements import tetra_rule,triangle_rule,shape,PAIRS
from src.p2_fem import QuadraticStVK
from src.fast_fem_kernels import FastStVK


def geometry():
    p=np.array([[0.,0,0],[.01,0,0],[0,.01,0],[0,0,.01],[.01,.01,.01]])
    return p,np.array([[0,1,2,3],[1,2,3,4]]),np.array([[1,2,4]])


def test_positive_rules_integrate_required_polynomial_moments():
    b,w=tetra_rule();assert len(w)==14 and np.all(w>0)
    for powers in product(range(5),repeat=4):
        degree=sum(powers)
        if degree>4:continue
        exact=6*np.prod([factorial(p) for p in powers])/factorial(degree+3)
        np.testing.assert_allclose(np.dot(w,np.prod(b**powers,axis=1)),exact,rtol=3e-13,atol=1e-15)
    b,w=triangle_rule()
    for powers in product(range(6),repeat=3):
        degree=sum(powers)
        if degree>5:continue
        exact=np.prod([factorial(p) for p in powers])/factorial(degree+2)
        np.testing.assert_allclose(np.dot(w,np.prod(b**powers,axis=1)),exact,rtol=5e-13,atol=1e-15)


def test_affine_patch_matches_P1_energy_force_and_follower_tangent():
    p,t,f=geometry();p2=QuadraticStVK(p,t,f,np.zeros(len(p),dtype=bool));p1=FastStVK(p,t,f)
    edges=np.unique(np.sort(t[:,PAIRS].reshape(-1,2),axis=1),axis=0)
    def restrict(g):
        result=g[:len(p)].copy()
        for i,edge in enumerate(edges):np.add.at(result,edge,g[len(p)+i]*.5)
        return result
    deformation=np.array([[.03,.01,0],[0,-.02,.02],[.01,0,.04]])
    direction=np.array([[.01,-.03,0],[.01,.02,0],[0,0,.02]])
    e1,g1,j1=p1.evaluate(p@deformation.T,1100.)
    e2,g2,j2=p2.evaluate(p2.rest@deformation.T,1100.)
    np.testing.assert_allclose(e1,e2,rtol=1e-12)
    np.testing.assert_allclose(g1,restrict(g2),rtol=1e-11,atol=1e-12)
    np.testing.assert_allclose(p1.tangent(p@direction.T),restrict(p2.tangent(p2.rest@direction.T)),rtol=1e-11,atol=1e-12)
    np.testing.assert_allclose(j2,j1[:,None]+np.zeros_like(j2),atol=1e-14)


def test_quadratic_nonlinear_tangent_matches_finite_difference():
    p,t,f=geometry();backend=QuadraticStVK(p,t,f,np.zeros(len(p),dtype=bool));rng=np.random.default_rng(541)
    u=rng.normal(size=backend.rest.shape)*.0001;v=rng.normal(size=u.shape)*.001
    backend.evaluate(u,1200.);expected=backend.tangent(v).copy()
    plus=backend.evaluate(u+1e-5*v,1200.)[1].copy();minus=backend.evaluate(u-1e-5*v,1200.)[1].copy()
    np.testing.assert_allclose((plus-minus)/2e-5,expected,rtol=2e-7,atol=2e-10)


def test_consistent_mass_is_positive_symmetric_and_preserves_total_mass():
    p,t,f=geometry();backend=QuadraticStVK(p,t,f,np.zeros(len(p),dtype=bool));rng=np.random.default_rng(142)
    x=rng.normal(size=backend.rest.shape);y=rng.normal(size=x.shape);mx=backend.mass_action(x);my=backend.mass_action(y)
    assert np.sum(x*mx)>0
    np.testing.assert_allclose(np.sum(x*my),np.sum(y*mx),rtol=1e-12)
    np.testing.assert_allclose(backend.mass_action(np.ones_like(x)).sum(axis=0),1000*backend.volume.sum(),rtol=1e-12)
