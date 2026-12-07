from src.population_error_audit import describe


def test_patient_summary_keeps_high_error_and_deterministic_ci():
    values=[.01,.02,1.2]
    result=describe(values)
    assert result['n']==3 and result['maximum']==1.2
    assert result['median_relative_rmse']==.02
    assert result['mean_relative_rmse']>.4
    assert result['mean_bootstrap_95CI']==describe(values)['mean_bootstrap_95CI']
    assert describe([]) is None
