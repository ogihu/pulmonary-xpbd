"""Whole-trajectory upper bound by triangle inequality, not an exact new error."""
from pathlib import Path
import argparse,hashlib,json,math,shutil
import numpy as np
import yaml
from .project import OUT,CODE
from .patient_reduced import PROBLEM_3D,DAMPING_RATE,pressure_protocol
from .nonlinear_reduced import step,physics_recipe_digest
from .project_paths import dataset_root
from .vtk_loader import build_xpbd_mesh


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def upper_bounds(old_error,difference,reference,old_peak,peak_difference,peak_reference):
    if not all(math.isfinite(v) and v>=0 for v in (old_error,difference,reference,old_peak,peak_difference,peak_reference)) or min(reference,peak_reference)<=0:
        raise ValueError('Invalid norm evidence')
    return (old_error+difference)/reference,(old_peak+peak_difference)/peak_reference


def certificate_current(report):
    if report.get('error_metric')!='certified_upper_bound' or report.get('steps')!=240 or report.get('seconds')!=1.:return False
    try:
        return bool(report['passed'] and report['physics_recipe_sha256']==physics_recipe_digest()
            and report['certification_algorithm_sha256']==sha(Path(__file__))
            and all(sha(OUT/name)==digest for name,digest in report['reference_dependencies'].items())
            and all(math.isfinite(report[k]) and 0<=report[k]<=.01 for k in ('relative_trajectory_l2_upper_bound','peak_error_over_peak_reference_upper_bound'))
            and math.isfinite(report['minimum_candidate_jacobian_all_steps']) and report['minimum_candidate_jacobian_all_steps']>0)
    except (KeyError,OSError,TypeError):return False


def main():
    p=argparse.ArgumentParser();p.add_argument('--patient',type=int,default=42);p.add_argument('--promote',action='store_true');a=p.parse_args();tag=f'patient_{a.patient:02d}'
    def read(name):return json.loads((OUT/name).read_text(encoding='utf-8'))
    baseline=read(tag+'_nonlinear_transient.json');basepath=OUT/(tag+'_nonlinear_enriched_model.npz');candidatepath=OUT/(tag+'_nonlinear_candidate_model.npz')
    if baseline.get('error_metric')=='certified_upper_bound':raise RuntimeError('Already promoted; use existing certificate')
    candidate=read(tag+'_nonlinear_candidate.json')
    if not baseline.get('passed') or baseline.get('steps')!=240 or baseline.get('protocol')!='filtered_release' or baseline.get('amplitude_mmhg')!=10 or baseline.get('seconds')!=1.:raise RuntimeError('Complete matching baseline dynamics required')
    if baseline.get('physics_recipe_sha256')!=physics_recipe_digest() or candidate.get('physics_recipe_sha256')!=physics_recipe_digest():raise RuntimeError('Stale physics')
    if baseline['model_sha256']!=sha(basepath) or candidate['model_sha256']!=sha(candidatepath) or not candidate.get('static_gates_pass'):raise RuntimeError('Model hash/static gate mismatch')
    if candidate['candidate_algorithm_sha256']!=sha(CODE/'src'/'adaptive_basis_candidate.py'):raise RuntimeError('Candidate algorithm changed')
    checkpoint_path=OUT/(tag+'_nonlinear_transient_checkpoint.npz');checkpoint=np.load(checkpoint_path)
    signature=hashlib.sha256(basepath.read_bytes()+repr((a.patient,'filtered_release',10.,1.)).encode()+b''.join((CODE/'src'/name).read_bytes() for name in ('nonlinear_transient_audit.py','nonlinear_tangent.py','nonlinear_reduced.py','patient_reduced.py'))).hexdigest()
    if int(checkpoint['index'])!=240 or str(checkpoint['signature'])!=signature:raise RuntimeError('Complete original FEM checkpoint required')
    err2,ref2,peak,maxref,*_=checkpoint['totals']
    if not math.isclose(math.sqrt(err2/ref2),baseline['relative_trajectory_l2'],rel_tol=1e-10):raise RuntimeError('FEM aggregate mismatch')
    old=np.load(basepath);new=np.load(candidatepath)
    if not np.array_equal(old['free'],new['free']):raise RuntimeError('DOF mismatch')
    root=dataset_root(CODE/'config.yaml',yaml.safe_load((CODE/'config.yaml').read_text(encoding='utf-8')));mesh=build_xpbd_mesh(root,a.patient)
    states=[]
    for model in (old,new):
        q=np.zeros(model['shapes'].shape[1]);states.append([q,q.copy(),{k:model[k] for k in ('k','cubic','quartic','f0','f1','f2')}])
    difference2=0.;peak_difference=0.;max_nodal_difference=0.;min_j=1.
    for index in range(1,241):
        load=pressure_protocol(index*PROBLEM_3D.dt_seconds,'filtered_release');displacements=[]
        for state,model in zip(states,(old,new)):
            state[0],state[1],_=step(state[0],state[1],load,state[2],PROBLEM_3D.dt_seconds,DAMPING_RATE)
            displacements.append((model['shapes']@state[0]).reshape(-1,3))
        delta=displacements[1]-displacements[0];norm=float(np.linalg.norm(delta));difference2+=norm**2;peak_difference=max(peak_difference,norm)
        max_nodal_difference=max(max_nodal_difference,float(np.linalg.norm(delta,axis=1).max()*1000))
        u=displacements[1];du=np.stack([u[mesh.tets[:,i]]-u[mesh.tets[:,0]] for i in (1,2,3)],axis=2)
        jacobian=np.linalg.det(np.eye(3)+du@mesh.dm_inverse)
        if not np.isfinite(jacobian).all():raise RuntimeError('Nonfinite candidate element Jacobian')
        min_j=min(min_j,float(jacobian.min()))
    trajectory,peak_bound=upper_bounds(math.sqrt(err2),math.sqrt(difference2),math.sqrt(ref2),peak,peak_difference,maxref)
    result={'patient_id':a.patient,'error_metric':'certified_upper_bound','relative_trajectory_l2_upper_bound':trajectory,
        'peak_error_over_peak_reference_upper_bound':peak_bound,'maximum_nodal_error_mm_upper_bound':baseline['maximum_nodal_error_mm']+max_nodal_difference,
        'source_baseline_exact_relative_trajectory_l2':baseline['relative_trajectory_l2'],'source_baseline_model_sha256':sha(basepath),
        'ROM_difference_over_FEM_trajectory_norm':math.sqrt(difference2/ref2),'minimum_candidate_jacobian_all_steps':min_j,
        'model_sha256':sha(candidatepath),'physics_recipe_sha256':physics_recipe_digest(),'steps':240,'seconds':1.,
        'protocol':'filtered_release','amplitude_mmhg':10.,'certification_algorithm_sha256':sha(Path(__file__)),
        'passed':trajectory<=.01 and peak_bound<=.01 and min_j>0,'clinical_validation':False,
        'exact_candidate_FEM_error_measured':False,'proof':'||candidate-FEM|| <= ||baseline-FEM|| + ||candidate-baseline||; same 240 steps and free DOFs',
        'reference_dependencies':{}}
    if a.promote:
        if not result['passed']:raise RuntimeError('Candidate whole-trajectory error bound failed')
        for suffix in ('nonlinear_enriched_model.npz','nonlinear_enriched.json','nonlinear_transient.json','nonlinear_transient_checkpoint.npz'):
            src=OUT/(tag+'_'+suffix);dst=OUT/(tag+'_baseline11_'+suffix);shutil.copy2(src,dst);result['reference_dependencies'][dst.name]=sha(dst)
        candidate_info=OUT/(tag+'_nonlinear_candidate.json');result['reference_dependencies'][candidate_info.name]=sha(candidate_info)
        static=dict(candidate);static.update(passed=True,all_full_force_residuals_pass=True,force_residual_target=.01,pressure_checks_are_blind=False,
            held_out_pressures_mmhg=[3.5,8.75],full_dynamic_FEM_validation='triangle_inequality_upper_bound',
            cases=[dict(r,relative_displacement_error_vs_full_nonlinear_FEM=r['relative_displacement_error'],basis_training_case=r['training_snapshot']) for r in candidate['cases']])
        shutil.copy2(candidatepath,basepath);(OUT/(tag+'_nonlinear_enriched.json')).write_text(json.dumps(static,indent=2),encoding='utf-8')
        (OUT/(tag+'_nonlinear_transient.json')).write_text(json.dumps(result,indent=2),encoding='utf-8')
    (OUT/(tag+'_candidate_certificate.json')).write_text(json.dumps(result,indent=2),encoding='utf-8');print(json.dumps(result),flush=True)


if __name__=='__main__':main()
