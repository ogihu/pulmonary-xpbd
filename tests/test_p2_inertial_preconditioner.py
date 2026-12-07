import numpy as np
import pytest
from src.balanced_tube_mesh import mesh
from src.p2_dynamic import QuadraticDynamic
from src.p2_inertial_preconditioner import dynamic_reference


@pytest.mark.parametrize('hz',[240,480,960])
def test_inertia_is_only_in_auxiliary_solver_and_does_not_change_dynamic_solution(hz):
    from src import p2_reference
    original=p2_reference.build
    baseline=QuadraticDynamic(*mesh(1,1,2),dt=1/hz)
    candidate=dynamic_reference(*mesh(1,1,2),dt=1/hz)
    assert p2_reference.build is original
    for pressure in (200.,700.,300.,0.):
        baseline.advance(pressure);metrics=candidate.advance(pressure)
        assert np.linalg.norm(candidate.u-baseline.u)/max(np.linalg.norm(baseline.u),1e-30)<1e-7
        assert metrics['relative_force_residual']<=1e-7 or metrics['absolute_force_residual_N']<=1e-12
