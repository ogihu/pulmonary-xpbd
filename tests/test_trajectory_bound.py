import numpy as np
import pytest
from src.certify_enriched_candidate import upper_bounds


@pytest.mark.parametrize('direction',[1.,-1.])
def test_error_bound_covers_both_addition_and_cancellation(direction):
    truth=np.array([[1.,2.],[3.,4.]])
    baseline=truth+np.array([[.1,.2],[-.3,.4]])
    candidate=baseline+direction*(baseline-truth)*.7
    bound,peak=upper_bounds(np.linalg.norm(baseline-truth),np.linalg.norm(candidate-baseline),np.linalg.norm(truth),
        np.linalg.norm(baseline-truth,axis=1).max(),np.linalg.norm(candidate-baseline,axis=1).max(),np.linalg.norm(truth,axis=1).max())
    assert np.linalg.norm(candidate-truth)/np.linalg.norm(truth)<=bound+1e-15
    assert np.linalg.norm(candidate-truth,axis=1).max()/np.linalg.norm(truth,axis=1).max()<=peak+1e-15
    if direction<0:assert np.linalg.norm(candidate-truth)/np.linalg.norm(truth)<bound/2


def test_zero_reference_cannot_certify_relative_accuracy():
    with pytest.raises(ValueError):upper_bounds(0,0,0,0,0,0)
