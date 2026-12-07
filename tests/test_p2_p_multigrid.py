import numpy as np
from src.balanced_tube_mesh import mesh
from src.p2_fem import QuadraticStVK
from src.p2_elements import PAIRS
from src.p2_p_multigrid import endpoints,restrict,prolong,dynamic_reference,fine_diagonal
from src.p2_dynamic import QuadraticDynamic


def test_linear_transfer_preserves_fields_and_virtual_work():
    rest,tets,faces,fixed=mesh(1,1,2);b=QuadraticStVK(rest,tets,faces,fixed)
    edges=endpoints(b.cells,b.corners,np.asarray(PAIRS),len(rest),len(b.rest))
    field=rest@np.diag([.2,.3,.4])+1.
    np.testing.assert_allclose(prolong(field,edges),b.rest@np.diag([.2,.3,.4])+1.,atol=1e-14)
    rng=np.random.default_rng(89);fine=rng.normal(size=b.rest.shape);coarse=rng.normal(size=rest.shape)
    np.testing.assert_allclose(np.sum(prolong(coarse,edges)*fine),np.sum(coarse*restrict(fine,edges,len(rest))),rtol=1e-12)


def test_auxiliary_grid_keeps_consistent_P2_solution():
    args=mesh(1,1,2);baseline=QuadraticDynamic(*args);candidate=dynamic_reference(*args)
    for pressure in (200.,700.,300.,0.):
        baseline.advance(pressure,force_rtol=1e-9,force_atol_N=1e-13)
        metrics=candidate.advance(pressure,force_rtol=1e-9,force_atol_N=1e-13)
        assert np.linalg.norm(baseline.u-candidate.u)/max(np.linalg.norm(baseline.u),1e-30)<1e-7
        assert metrics['relative_force_residual']<=1e-9 or metrics['absolute_force_residual_N']<=1e-13


def test_fine_diagonal_matches_actual_tangent_and_consistent_mass():
    b=QuadraticStVK(*mesh(1,1,2));dt=1/240
    diagonal=fine_diagonal(b.cells,b.gl,b.volume,b.derivatives,b.weights,b.n,len(b.rest),b.mu,b.lam,dt)
    b.evaluate(np.zeros_like(b.rest),0.)
    for node in (0,len(b.original_rest),len(b.rest)-1):
        for axis in range(3):
            direction=np.zeros_like(b.rest);direction[node,axis]=1.
            actual=(b.tangent(direction)+b.mass_action(direction)/dt**2)[node]
            np.testing.assert_allclose(diagonal[node,:,axis],actual,rtol=1e-12,atol=1e-9)
