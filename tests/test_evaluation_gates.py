from src.evaluate import foundation_gate,error_chain_assessment


def test_accuracy_without_force_balance_is_not_verified():
    metrics={'fem_displacement_rms_mm':1.,'xpbd_displacement_rms_mm':1.,
        'relative_displacement_rmse':.01,'area_relative_error':.001,
        'mean_displacement_cosine':.9999,'final_step_mm':0.,'converged':True,
        'inverted_tets':0,'force_residual_relative':.4}
    gate=foundation_gate(metrics,{})
    assert gate['numerical_accuracy_pass']
    assert not gate['paper_accuracy_pass']
    assert not gate['equilibrium_pass']


def test_incomparable_percentages_have_no_numeric_upper_bound():
    assert error_chain_assessment({'area_relative_error':.01})['triangle_inequality_area_upper_bound'] is None


def test_missing_structure_evidence_cannot_default_to_pass():
    metrics={'fem_displacement_rms_mm':1.,'xpbd_displacement_rms_mm':1.,
        'relative_displacement_rmse':.01,'area_relative_error':.001,
        'mean_displacement_cosine':.9999,'final_step_mm':0.,'converged':True,
        'inverted_tets':0,'force_residual_relative':1e-6}
    gate=foundation_gate(metrics,{})
    assert not gate['structure_pass']
    assert not gate['paper_accuracy_pass']
    assert not gate['journal_readiness_established']
