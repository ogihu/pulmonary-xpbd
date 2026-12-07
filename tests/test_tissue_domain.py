import numpy as np
from src.assess_tissue_limits import stvk_plane_stress


def test_stvk_thickness_collapse_is_not_silently_scored_as_valid_tissue():
    prediction,valid,l3=stvk_plane_stress(np.array([[1.,1.],[1.05,1.05],[1.5,1.5]]),206000,.45)
    assert valid.tolist()==[True,True,False]
    assert np.isnan(prediction[-1]).all() and l3[-1]<0
    np.testing.assert_allclose(prediction[0],0,atol=1e-12)
