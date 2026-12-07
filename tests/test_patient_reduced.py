from dataclasses import replace
from types import SimpleNamespace
import numpy as np
from src.patient_problem import PATIENT_BASELINE
from src.patient_reduced import prepare_reduction,verify_transient,retention
from src.verified_linear import prepare


def small_mesh():
    p=np.array([[0.,0,0],[.01,0,0],[0,.01,0],[0,0,.01]])
    return SimpleNamespace(rest_points_m=p,tets=np.array([[0,1,2,3]]),
        fixed_mask=np.array([True,False,False,False]),pressure_triangles=np.array([[1,2,3]]))


def test_3d_boundary_does_not_project_free_z():
    mesh=small_mesh();system,_,_=replace(PATIENT_BASELINE,boundary_mode='end_xyz_fixed').build(mesh)
    assert np.all(system.inverse_mass.reshape(-1,3)[1:,2]>0)
    assert np.all(system.inverse_mass[:3]==0)


def test_continuous_damping_is_independent_of_substep_count():
    assert np.isclose(retention(.01),retention(.001)**10)


def test_reduced_dynamic_matches_full_3d_fem_over_release():
    p=np.array([[0.,0,0],[.01,0,0],[0,.01,0],[0,0,.01]])
    fixed=np.ones_like(p,dtype=bool);fixed[3]=False
    system=prepare(p,np.array([[0,1,2,3]]),206000,.45,1000,fixed)
    force=np.zeros_like(p);force[3]=[.01,.005,.003]
    model=prepare_reduction(system,force,rank=3,dt=1/240)
    report=verify_transient(model,'release',seconds=.75)
    assert report['trajectory_relative_l2']<1e-10
    assert report['peak_error_over_peak_reference']<1e-10
