import numpy as np
from src.p2_dynamic import CachedConsistentMass
from src.p2_fem import QuadraticStVK
from tests.test_p2_fem import geometry


def test_cached_mass_matches_original_quadrature_for_arbitrary_fields_and_density():
    p,t,f=geometry();b=QuadraticStVK(p,t,f,np.zeros(len(p),dtype=bool))
    cached=CachedConsistentMass(b);rng=np.random.default_rng(491)
    for density in (1.,1000.,1075.):
        value=rng.normal(size=b.rest.shape)
        np.testing.assert_allclose(cached(value,density),b.mass_action(value,density),rtol=2e-13,atol=1e-24)


def test_cached_mass_preserves_bilinear_symmetry_positive_energy_and_total_mass():
    p,t,f=geometry();b=QuadraticStVK(p,t,f,np.zeros(len(p),dtype=bool));cached=CachedConsistentMass(b)
    rng=np.random.default_rng(940);u=rng.normal(size=b.rest.shape);v=rng.normal(size=b.rest.shape)
    assert np.sum(u*cached(u))>0
    np.testing.assert_allclose(np.sum(u*cached(v)),np.sum(v*cached(u)),rtol=1e-13)
    constant=np.ones_like(u)
    np.testing.assert_allclose(cached(constant).sum(axis=0),np.full(3,1000*b.volume.sum()),rtol=1e-13)
