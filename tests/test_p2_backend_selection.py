import copy
import pytest
from src.p2_solver_backend import qualification_current,cycle_qualification_current


def receipt():
    return {'state':'complete','passed':True,'implementation_sha256':'current',
            'cpu_tangent_seconds':[.04]*4,'gpu_state_update_and_tangent_seconds':[.007]*4,
            'tangent_relative_L2_errors':[3e-16]*4,
            'finite_difference_force_relative_L2_errors':[1e-8]*4,
            'dynamic_checks':[{'rate_hz':hz,'passed':True,'relative_displacement_errors':[1e-12]*4} for hz in (240,480,960)]}


def test_only_current_numerically_qualified_transfer_inclusive_gpu_is_eligible():
    assert qualification_current(receipt(),'current')


@pytest.mark.parametrize('issue',['stale','running','slow','nonfinite','wrong_tangent','wrong_force_derivative','missing_rate','bad_release'])
def test_unqualified_gpu_does_not_silently_replace_CPU(issue):
    r=copy.deepcopy(receipt())
    if issue=='stale':r['implementation_sha256']='old'
    if issue=='running':r['state']='running'
    if issue=='slow':r['gpu_state_update_and_tangent_seconds']=[.08]*4
    if issue=='nonfinite':r['cpu_tangent_seconds'][0]=float('nan')
    if issue=='wrong_tangent':r['tangent_relative_L2_errors'][0]=.01
    if issue=='wrong_force_derivative':r['finite_difference_force_relative_L2_errors'][0]=.01
    if issue=='missing_rate':r['dynamic_checks'].pop()
    if issue=='bad_release':r['dynamic_checks'][1]['relative_displacement_errors'][-1]=.02
    assert not qualification_current(r,'current')


def test_short_or_failed_cycles_cannot_enable_GPU():
    record={'state':'complete','passed':True,'implementation_sha256':'current','completed_steps':1200,
        'completed_cycles':5,'all_time_steps_compared':True,'relative_volume_trajectory_L2':1e-12,
        'peak_volume_error_ratio':1e-11,'minimum_quadrature_jacobian':.9,
        'cycles':[{'relative_volume_trajectory_L2':1e-12} for _ in range(5)]}
    assert cycle_qualification_current(record,'current')
    for field,value in [('completed_steps',240),('completed_cycles',1),('all_time_steps_compared',False),
        ('implementation_sha256','old'),('relative_volume_trajectory_L2',.02),('minimum_quadrature_jacobian',-1.)]:
        bad=copy.deepcopy(record);bad[field]=value
        assert not cycle_qualification_current(bad,'current')
