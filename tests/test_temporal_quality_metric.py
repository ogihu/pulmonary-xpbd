import numpy as np
from src.temporal_quality_audit import relative_mass_error


def test_quality_comparison_uses_volume_weighting_and_is_unit_invariant():
    reference=np.ones((1,2,3));delta=np.array([[[.1,.1,.1],[0,0,0]]]);mass=np.array([1.,3.])
    assert np.isclose(relative_mass_error(delta,reference,mass),.05)
    assert np.isclose(relative_mass_error(delta*1000,reference*1000,mass),.05)
