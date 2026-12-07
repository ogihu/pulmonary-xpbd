"""Offline static equilibrium verification on a patient-shaped mesh.

Reference-area 10 mmHg engineering increment, zero initial stress. Identical
linear material/tets/BCs for XPBD and direct FEM; not original PULSE equivalence.
"""
from pathlib import Path
from time import perf_counter
import argparse
import json
import numpy as np
import yaml
from scipy.sparse.linalg import spsolve
from .verified_linear import prepare,residual
from .coupled_xpbd import CoupledLinearXPBD
from .vtk_loader import build_xpbd_mesh,MMHG_TO_PA,result_path,read_unstructured_grid,grid_points_m
from .xpbd_solver import _add_pressure_forces
from .project_paths import dataset_root
from .patient_problem import PATIENT_BASELINE


def finalize_geometry_report(mesh,u,report):
    from .continuum_xpbd import deformation_jacobians
    from .geometry_load_audit import boundary_quality
    jac=deformation_jacobians(mesh,mesh.rest_points_m+u)
    result=dict(report)
    result['numerical_passed']=bool(report.get('numerical_passed',report['passed']))
    result['minimum_jacobian']=float(jac.min())
    result['inverted_tets']=int((jac<=0).sum())
    result['geometry_range_passed']=bool(np.isfinite(jac).all() and np.all(jac>0))
    result['pressure_boundary_check']=boundary_quality(mesh.pressure_triangles,mesh.fixed_mask)
    result['passed']=bool(result['numerical_passed'] and result['geometry_range_passed']
        and result['pressure_boundary_check']['open_rims_only_on_fully_fixed_nodes'])
    return result


def main():
    root=Path(__file__).resolve().parents[2];out=root/'03_분석결과'/'09_verified_upgrade'
    profile=json.loads((out/'population_profile.json').read_text(encoding='utf-8'))
    parser=argparse.ArgumentParser();parser.add_argument('--patient',type=int,default=profile['development_stratum_medoids']['pediatric'])
    parser.add_argument('--maximum-steps',type=int,default=1200)
    parser.add_argument('--refresh-geometry-only',action='store_true');args=parser.parse_args()
    cfg_path=root/'02_분석코드'/'config.yaml';data=dataset_root(cfg_path,yaml.safe_load(cfg_path.read_text(encoding='utf-8')))
    mesh=build_xpbd_mesh(data,args.patient);fixed=np.repeat(mesh.fixed_mask[:,None],3,axis=1);fixed[:,2]=True
    if args.refresh_geometry_only:
        path=out/f'patient_{args.patient:02d}_coupled_static_verification.json'
        saved=np.load(out/f'patient_{args.patient:02d}_coupled_static.npz')
        report=finalize_geometry_report(mesh,saved['displacement'],json.loads(path.read_text(encoding='utf-8')))
        report['geometry_metrics_refreshed_from_saved_state']=True
        path.write_text(json.dumps(report,indent=2),encoding='utf-8')
        print(json.dumps({k:report[k] for k in ('patient_id','minimum_jacobian','inverted_tets','passed')}));return
    started=perf_counter();system,force,contract=PATIENT_BASELINE.build(mesh)
    dt=PATIENT_BASELINE.dt_seconds;solver=CoupledLinearXPBD(system,dt,rtol=1e-8)
    expected=np.zeros(system.rest.size);expected[solver.free]=spsolve(solver.k,force.ravel()[solver.free])
    preparation=perf_counter()-started;u=np.zeros_like(force);v=u.copy();stable=0;history=[]
    running=perf_counter();force_error=float('inf');state_error=float('inf')
    for step in range(1,args.maximum_steps+1):
        fraction=min(step/20,1)
        u,v=solver.step(u,v,force*fraction,retention=.95)
        if step%10==0 and step>=20:
            force_error=residual(system,u,force)
            state_error=float(np.linalg.norm(u.ravel()-expected)/np.linalg.norm(expected))
            stable=stable+1 if force_error<=1e-3 and state_error<=1e-3 else 0
            history.append({'step':step,'force_residual_relative':force_error,'same_FEM_relative_error':state_error})
            if step%100==0:print(json.dumps(history[-1]),flush=True)
            if stable>=3:break
    pulse=grid_points_m(read_unstructured_grid(result_path(data,args.patient,206,20)))-mesh.rest_points_m
    report={'patient_id':args.patient,'selection':'development_morphology_medoid' if args.patient in profile['development_stratum_medoids'].values() else 'explicit_requested_case',
        'problem_contract':contract,
        'scope':'offline_static_same_linear_problem_not_original_PULSE_or_biology',
        'pressure_increment_mmhg':10,'young_pa':206000,'initial_stress_implemented':False,
        'pressure_mode':'reference_area_incremental_engineering_test','dt_seconds':dt,'artificial_velocity_retention':.95,
        'steps':step,'simulated_seconds':step*dt,'preparation_and_FEM_reference_seconds':preparation,
        'XPBD_wall_seconds':perf_counter()-running,'force_residual_relative':force_error,
        'relative_displacement_error_vs_same_FEM':state_error,'numerical_design_target':1e-3,
        'relative_difference_vs_PULSE_under_non_equivalent_model':float(np.linalg.norm(u-pulse)/np.linalg.norm(pulse)),
        'passed':stable>=3,'original_PULSE_reproduction_verified':False,'runtime_in_Unity':False,'history':history}
    report=finalize_geometry_report(mesh,u,report)
    np.savez_compressed(out/f'patient_{args.patient:02d}_coupled_static.npz',rest=mesh.rest_points_m,displacement=u)
    (out/f'patient_{args.patient:02d}_coupled_static_verification.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps({k:v for k,v in report.items() if k!='history'},indent=2))
    if not report['passed']:raise SystemExit(1)


if __name__=='__main__':main()
