"""Same-problem patient-mesh XPBD convergence, separate from PULSE equivalence.

One implicit-Euler step from rest. Scalar and joint local strain projection use
identical material, nodal masses, constrained DOFs, load and time step. This is
not a static or biological validation and does not replace the 60-case error audit.
"""
from pathlib import Path
from time import perf_counter
import json
import numpy as np
import yaml
from scipy.sparse import diags
from scipy.sparse.linalg import spsolve
from .project_paths import dataset_root
from .vtk_loader import build_xpbd_mesh,MMHG_TO_PA
from .xpbd_solver import _add_pressure_forces
from .verified_linear import prepare,implicit_step,reduced_stiffness
from .block_xpbd import prepare_blocks,implicit_step_block
from .patient_problem import PATIENT_BASELINE


def main():
    root=Path(__file__).resolve().parents[2];out=root/'03_분석결과'/'09_verified_upgrade'
    profile=json.loads((out/'population_profile.json').read_text(encoding='utf-8'))
    cfg_path=root/'02_분석코드'/'config.yaml';data=dataset_root(cfg_path,yaml.safe_load(cfg_path.read_text(encoding='utf-8')))
    reports=[]
    from .coupled_xpbd import CoupledLinearXPBD
    for patient in sorted(set(profile['development_stratum_medoids'].values())):
        mesh=build_xpbd_mesh(data,patient);fixed=np.repeat(mesh.fixed_mask[:,None],3,axis=1);fixed[:,2]=True
        system,force,contract=PATIENT_BASELINE.build(mesh)
        dt=PATIENT_BASELINE.dt_seconds;zero=np.zeros_like(force)
        started=perf_counter();k,free=reduced_stiffness(system)
        dynamic=k+diags(1/(system.inverse_mass[free]*dt*dt))
        f=force.ravel()[free];expected=np.zeros(system.rest.size)
        expected[free]=spsolve(dynamic,f);reference_time=perf_counter()-started
        started=perf_counter();blocks=prepare_blocks(system,dt);block_preparation=perf_counter()-started
        # Warm compiled kernels; report element-block precomputation separately.
        implicit_step(system,zero,zero,force,dt,1,.99)
        implicit_step_block(system,zero,zero,force,dt,1,.99,blocks)
        cases=[]
        for iterations in (1,4,16):
            for variant in ('scalar','block'):
                started=perf_counter()
                if variant=='scalar':u,_=implicit_step(system,zero,zero,force,dt,iterations,.99)
                else:u,_=implicit_step_block(system,zero,zero,force,dt,iterations,.99,blocks)
                elapsed=perf_counter()-started;flat=u.ravel()
                relative=float(np.linalg.norm(flat-expected)/np.linalg.norm(expected))
                balance=float(np.linalg.norm(dynamic@flat[free]-f)/np.linalg.norm(f))
                cases.append({'iterations':iterations,'projector':variant,'relative_displacement_error':relative,
                    'dynamic_equilibrium_residual_relative':balance,'projection_and_step_seconds':elapsed})
        started=perf_counter();coupled=CoupledLinearXPBD(system,dt);coupled_preparation=perf_counter()-started
        started=perf_counter();u,_=coupled.step(zero,zero,force);elapsed=perf_counter()-started
        predictor=dt*dt*system.inverse_mass*force.ravel()
        cases.append({'iterations':coupled.last_iterations,'projector':'globally_coupled_linear_KKT',
            'relative_displacement_error':float(np.linalg.norm(u.ravel()-expected)/np.linalg.norm(expected)),
            'dynamic_equilibrium_residual_relative':coupled.last_residual,
            'projection_and_step_seconds':elapsed,'simulated_seconds':dt,
            'simulation_to_wall_ratio':dt/elapsed,'kkt_residuals':coupled.kkt_residuals(u,predictor)})
        report={'patient_id':patient,'problem_contract':contract,'nodes':len(mesh.rest_points_m),'tets':len(mesh.tets),
            'dt_seconds':dt,'incremental_engineering_pressure_mmhg':10,'young_pa':206000,
            'reference_assembly_and_solve_seconds':reference_time,'block_preparation_seconds':block_preparation,
            'coupled_operator_preparation_seconds':coupled_preparation,
            'cases':cases,'one_dynamic_step_only':True,'PULSE_prestress_equivalence_claimed':False,
            'patient_wall_response_validation_claimed':False}
        reports.append(report);print(json.dumps(report,indent=2),flush=True)
    (out/'patient_projector_benchmark.json').write_text(json.dumps({'scope':'matched_linear_dynamic_step_not_PULSE_static_or_biological_validation',
        'examples_selected_by_geometry_not_solver_error':True,'cases':reports},indent=2),encoding='utf-8')


if __name__=='__main__':main()
