import numpy as np
import pytest
from src.balanced_tube_mesh import mesh
from src.p2_fem import QuadraticStVK
from src.p2_chunked_state import ChunkedQuadraticStVK,dynamic_reference


def test_chunked_force_tangent_and_jacobians_match_across_boundaries():
    args=mesh(2,1,3);full=QuadraticStVK(*args)
    chunked=ChunkedQuadraticStVK(*args,chunk_elements=7)
    rng=np.random.default_rng(789)
    u=rng.normal(size=full.rest.shape)*1e-6
    direction=rng.normal(size=u.shape)*1e-5
    for pressure in (0.,333.,1000.):
        energy,force,jac=full.evaluate(u,pressure)
        actual_energy,actual_force,actual_jac=chunked.evaluate(u,pressure)
        np.testing.assert_allclose(actual_force,force,rtol=1e-12,atol=1e-13)
        np.testing.assert_array_equal(actual_jac,jac)
        assert actual_energy==pytest.approx(energy,rel=1e-12)
        np.testing.assert_allclose(chunked.tangent(direction),full.tangent(direction),rtol=1e-11,atol=1e-12)
    assert chunked.fs.nbytes+chunked.ss.nbytes < full.fs.nbytes+full.ss.nbytes


def test_isolated_factory_is_restored():
    from src import p2_reference
    original=p2_reference.QuadraticStVK
    reference=dynamic_reference(*mesh(1,1,2))
    assert isinstance(reference.backend,ChunkedQuadraticStVK)
    assert p2_reference.QuadraticStVK is original
