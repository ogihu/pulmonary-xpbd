"""Full-space dynamic equilibrium of reduced trajectories, independent of displacement error.

Tests 100 common 0.05-s samples across five cycles, never claims every-step force
verification. The 1% force diagnostic is additional to existing displacement gates.
"""
import gc,hashlib,json,time
from pathlib import Path
import numpy as np
from .project import CODE,OUT
from .extended_reference_run import EXT
from .extended_evidence import repeated_reference_valid
from .fast_fem_kernels import FastStVK
from .nonlinear_reduced import step
from .patient_reduced import pressure_protocol
from .vtk_loader import MMHG_TO_PA
from .xpbd_solver import _add_pressure_forces


def equilibrium(backend,displacement,inertia,pressure,free):
    _,gradient,jacobian=backend.evaluate(displacement,pressure)
    external=np.zeros_like(displacement)
    _add_pressure_forces(backend.rest+displacement,backend.faces,pressure,-1.,external)
    residual=(inertia+gradient).ravel()[free]
    external_norm=float(np.linalg.norm(external.ravel()[free]));inertial_norm=float(np.linalg.norm(inertia.ravel()[free]))
    absolute=float(np.linalg.norm(residual));scale=external_norm+inertial_norm
    return {'absolute_residual_N':absolute,'load_plus_inertia_scale_N':scale,'external_force_norm_N':external_norm,
        'relative_force_residual':absolute/max(scale,1e-8),'minimum_jacobian':float(jacobian.min())}


def audit(patient):
    tag=f'patient_{patient:02d}';base=EXT/f'{tag}_cycles5_dt240_level0_gpu_gpu_amg'
    report=json.loads(base.with_suffix('.json').read_text(encoding='utf-8'))
    if not repeated_reference_valid(report,patient):raise RuntimeError('Five-cycle displacement evidence is not current')
    model_path=OUT/f'{tag}_nonlinear_enriched_model.npz'
    if hashlib.sha256(model_path.read_bytes()).hexdigest()!=report['model_sha256']:raise RuntimeError('Model differs from repeated-cycle reference')
    with np.load(str(base)+'_fields.npz') as fields:
        if str(fields['signature'])!=report['signature']:raise RuntimeError('Reference fields signature mismatch')
        rest,tets,faces,fixed,mass=(fields[k] for k in ('rest','tets','faces','fixed','mass'))
        times=fields['times']
    with np.load(model_path) as archive:
        shapes=archive['shapes'];model={k:archive[k] for k in ('k','cubic','quartic','f0','f1','f2')}
    backend=FastStVK(rest,tets,faces,report['young_pa'],report['poisson']);free=np.flatnonzero(np.repeat(~fixed,3))
    q=np.zeros(shapes.shape[1]);velocity=q.copy();dt=report['dt_seconds'];decay=np.exp(-report['rate_per_second']*dt)
    sample_indices={round(float(t)/dt) for t in times};history=[];started=time.perf_counter()
    for index in range(1,report['steps']+1):
        previous=q.copy();previous_velocity=velocity.copy();scale=pressure_protocol((index%240)*dt,'filtered_release')
        q,velocity,_=step(q,velocity,scale,model,dt,report['rate_per_second'])
        if index not in sample_indices:continue
        displacement=(shapes@q).reshape(-1,3)
        inertia=mass[:,None]/dt**2*(shapes@(q-previous-decay*dt*previous_velocity)).reshape(-1,3)
        row=equilibrium(backend,displacement,inertia,10*MMHG_TO_PA*scale,free)
        history.append(dict(step=index,time_seconds=index*dt,pressure_increment_mmhg=10*scale,**row))
    loaded=[r for r in history if r['external_force_norm_N']>1e-8]
    integrated=float(np.sqrt(sum(r['absolute_residual_N']**2 for r in history)/max(sum(r['load_plus_inertia_scale_N']**2 for r in history),1e-30)))
    peak=max(r['relative_force_residual'] for r in loaded);minimum=min(r['minimum_jacobian'] for r in history)
    result={'patient_id':patient,'state':'complete','sample_count':len(history),'seconds':5,'all_time_steps_checked':False,
        'sampled_force_trajectory_relative_L2':integrated,'maximum_loaded_relative_force_residual':peak,'minimum_sampled_ROM_jacobian':minimum,
        'diagnostic_threshold':.01,'sampled_dynamic_force_gate_pass':len(history)==100 and integrated<=.01 and peak<=.01 and minimum>0,
        'force_normalization':'norm(external_force)+norm(inertial_force), free DOFs; 1e-8 N floor',
        'zero_load_samples_excluded_from_peak_relative_gate':True,'zero_load_absolute_residuals_retained':True,
        'does_not_replace_displacement_gate':True,'stress_accuracy_established':False,'clinical_validation':False,
        'model_sha256':report['model_sha256'],'physics_recipe_sha256':report['physics_recipe_sha256'],
        'reference_implementation_sha256':report['implementation_sha256'],'implementation_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'wall_seconds':time.perf_counter()-started,'history':history}
    (EXT/f'{tag}_sampled_dynamic_force.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    return result


def main():
    results=[]
    for patient in (9,15,42,52):
        result=audit(patient);results.append(result);gc.collect()
        print(json.dumps({k:result[k] for k in ('patient_id','sampled_force_trajectory_relative_L2','maximum_loaded_relative_force_residual','sampled_dynamic_force_gate_pass')}),flush=True)
    (EXT/'sampled_dynamic_force_summary.json').write_text(json.dumps({'state':'complete','cases':results,'all_cases_passed':all(r['sampled_dynamic_force_gate_pass'] for r in results)},indent=2),encoding='utf-8')


if __name__=='__main__':main()
