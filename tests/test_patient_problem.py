from dataclasses import replace
from types import SimpleNamespace
import numpy as np
from src.patient_problem import PATIENT_BASELINE
import pytest


@pytest.mark.parametrize('changes',[
    {'boundary_mode':'unsupported'}, {'constitutive':'HGO'},
    {'initial_stress':'prestress'}, {'pressure_mode':'follower'},
    {'dt_seconds':0}, {'pressure_increment_mmhg':float('nan')}])
def test_unimplemented_or_invalid_problem_cannot_be_silently_labelled(changes):
    with pytest.raises(ValueError):replace(PATIENT_BASELINE,**changes)


def test_shared_problem_fingerprint_detects_load_and_boundary_changes():
    mesh = SimpleNamespace(
        rest_points_m=np.array([[0.,0,0],[.01,0,0],[0,.01,0],[0,0,.01]]),
        tets=np.array([[0,1,2,3]]), pressure_triangles=np.array([[0,1,2]]),
        fixed_mask=np.array([True,False,False,False]))
    _, force, original = PATIENT_BASELINE.build(mesh)
    _, same_force, same = PATIENT_BASELINE.build(mesh)
    assert original['problem_sha256'] == same['problem_sha256']
    np.testing.assert_array_equal(force, same_force)
    _, double_force, changed = replace(PATIENT_BASELINE, pressure_increment_mmhg=20).build(mesh)
    np.testing.assert_allclose(double_force, 2*force)
    assert changed['problem_sha256'] != original['problem_sha256']
    mesh.fixed_mask[1] = True
    assert PATIENT_BASELINE.build(mesh)[2]['problem_sha256'] != original['problem_sha256']
