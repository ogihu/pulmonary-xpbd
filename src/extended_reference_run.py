"""Prespecified full nonlinear FEM/reduced repeated-load experiment.

Stores sampled full fields and per-cycle statistics; never resets a cycle's state.
Original verified experiments remain untouched in their previous directory.
"""
from pathlib import Path
import argparse,hashlib,json,time,os
import numpy as np
import yaml
from .project import OUT,CODE
from .project_paths import dataset_root
from .vtk_loader import build_xpbd_mesh,MMHG_TO_PA
from .patient_reduced import PROBLEM_3D,DAMPING_RATE,pressure_protocol
from .nonlinear_reduced import step,physics_recipe_digest
from .fast_fem_solver import FullReference,engine_digest
from .fem_discretization import refine

EXT=OUT.parent/'10_extended_verification'


def run(patient,cycles=1,dt=1/240,level=0,preconditioner='amg',backend='cpu',compare_rom=True,label=''):
    EXT.mkdir(exist_ok=True);tag=f'patient_{patient:02d}';name=f'{tag}_cycles{cycles}_dt{round(1/dt)}_level{level}_{backend}_{preconditioner}'
    if label:
        import re
        if not re.fullmatch('[a-zA-Z0-9_-]+',label):raise ValueError('Invalid trial label')
        name+='_'+label
    report_path=EXT/(name+'.json');engine=engine_digest();protocol_sha=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    source=dataset_root(CODE/'config.yaml',yaml.safe_load((CODE/'config.yaml').read_text(encoding='utf-8')));mesh=build_xpbd_mesh(source,patient)
    rest,tets,faces,fixed=mesh.rest_points_m,mesh.tets,mesh.pressure_triangles,mesh.fixed_mask.copy();levels=[]
    for _ in range(level):rest,tets,faces,fixed,edges=refine(rest,tets,faces,fixed);levels.append(edges)
    variant='candidate' if patient==15 else 'enriched';model_path=OUT/f'{tag}_nonlinear_{variant}_model.npz'
    saved=dict(np.load(model_path));model_sha=hashlib.sha256(model_path.read_bytes()).hexdigest();meta=json.loads((OUT/f'{tag}_nonlinear_{variant}.json').read_text(encoding='utf-8'))
    if meta.get('model_sha256')!=model_sha or meta.get('physics_recipe_sha256')!=physics_recipe_digest():raise RuntimeError('Stale reduced model')
    polynomial={k:saved[k] for k in ('k','cubic','quartic','f0','f1','f2')};q=np.zeros(saved['shapes'].shape[1]);rv=q.copy()
    if level:compare_rom=False
    definition={'patient_id':patient,'cycles':cycles,'period_seconds':1.,'dt_seconds':dt,'mesh_level':level,
        'nodes':len(rest),'elements':len(tets),'backend':backend,'preconditioner':preconditioner,'trial_label':label,
        'young_pa':PROBLEM_3D.young_pa,'poisson':PROBLEM_3D.poisson,'density_kg_m3':PROBLEM_3D.density_kg_m3,'rate_per_second':DAMPING_RATE,
        'pressure_increment_mmhg':[0,10],'pressure_transition_seconds':.2,'boundary':'fixed_original_end_surfaces_only',
        'initial_stress':'zero','physics_recipe_sha256':physics_recipe_digest(),'implementation_sha256':engine,'experiment_sha256':protocol_sha,
        'model_sha256':model_sha,'relative_force_tolerance':1e-6,'absolute_force_tolerance_N':1e-11,
        'full_state_reset_between_cycles':False,'clinical_validation':False,'OPENBLAS_NUM_THREADS':os.environ.get('OPENBLAS_NUM_THREADS')}
    gpu_files=('gpu_cuda_runtime.py','gpu_fem_backend.py','gpu_resident_cg.py','gpu_amg.py')
    gpu_sha=hashlib.sha256(b''.join((CODE/'src'/f).read_bytes() for f in gpu_files)).hexdigest() if backend=='gpu' else None
    definition['gpu_implementation_sha256']=gpu_sha
    signature=hashlib.sha256(json.dumps(definition,sort_keys=True).encode()+rest.tobytes()+tets.tobytes()+faces.tobytes()+fixed.tobytes()).hexdigest()
    start=time.perf_counter();reference=FullReference(rest,tets,faces,fixed,dt,preconditioner=preconditioner,backend=backend)
    err2=ref2=peak=maxref=maximum_node_error=0.;minimum_j=1.;full_time=rom_time=0.;history=[];sample_u=[];sample_times=[];cycles_report=[]
    cycle_err=cycle_ref=0.;nstep=round(cycles/dt);per_cycle=round(1/dt);every=round(.05/dt)
    checkpoint=EXT/(name+'_checkpoint.npz');begin=1
    if checkpoint.exists():
        old=np.load(checkpoint)
        if str(old['signature'])==signature:
            reference.u=old['u'];reference.v=old['v'];q=old['q'];rv=old['rv'];begin=int(old['index'])+1
            err2,ref2,peak,maxref,maximum_node_error,minimum_j,full_time,rom_time,cycle_err,cycle_ref=old['totals']
            history=json.loads(str(old['history']));cycles_report=json.loads(str(old['cycles_report']));sample_times=old['sample_times'].tolist();sample_u=list(old['sample_u'])
    definition.update(state='running',passed=False,setup_seconds=reference.setup_seconds,signature=signature)
    report_path.write_text(json.dumps(definition,indent=2),encoding='utf-8')
    try:
        for index in range(begin,nstep+1):
            time_in_cycle=(index%per_cycle)*dt;scale=pressure_protocol(time_in_cycle,'filtered_release')
            result=reference.advance(10*MMHG_TO_PA*scale);full_time+=result['wall_seconds'];minimum_j=min(minimum_j,result['minimum_jacobian'])
            field=reference.displacement()
            if compare_rom:
                now=time.perf_counter();q,rv,_=step(q,rv,scale,polynomial,dt,DAMPING_RATE);predicted=(saved['shapes']@q).reshape(-1,3);rom_time+=time.perf_counter()-now
                delta=predicted-field;error=float(np.linalg.norm(delta));norm=float(np.linalg.norm(field));err2+=error**2;ref2+=norm**2;cycle_err+=error**2;cycle_ref+=norm**2
                peak=max(peak,error);maxref=max(maxref,norm);maximum_node_error=max(maximum_node_error,float(np.linalg.norm(delta,axis=1).max()*1000))
            if index%every==0:
                sample_times.append(index*dt);sample_u.append(field.copy())
                history.append(dict(step=index,time_seconds=index*dt,**result));print(json.dumps({'case':name,**history[-1]}),flush=True)
                np.savez_compressed(checkpoint,signature=signature,index=index,u=reference.u,v=reference.v,q=q,rv=rv,
                    totals=np.array([err2,ref2,peak,maxref,maximum_node_error,minimum_j,full_time,rom_time,cycle_err,cycle_ref]),
                    history=json.dumps(history),cycles_report=json.dumps(cycles_report),sample_times=np.asarray(sample_times),sample_u=np.asarray(sample_u))
            if index%per_cycle==0:
                cycles_report.append({'cycle':index//per_cycle,'relative_trajectory_l2':float(np.sqrt(cycle_err/max(cycle_ref,1e-30))) if compare_rom else None,
                    'maximum_endpoint_displacement_mm':float(np.linalg.norm(field,axis=1).max()*1000)})
                cycle_err=cycle_ref=0.
                # Save after the cycle counters are finalized, not before.
                np.savez_compressed(checkpoint,signature=signature,index=index,u=reference.u,v=reference.v,q=q,rv=rv,
                    totals=np.array([err2,ref2,peak,maxref,maximum_node_error,minimum_j,full_time,rom_time,cycle_err,cycle_ref]),
                    history=json.dumps(history),cycles_report=json.dumps(cycles_report),sample_times=np.asarray(sample_times),sample_u=np.asarray(sample_u))
                if index==per_cycle and compare_rom:
                    first=dict(definition,state='complete',passed=err2<=.01**2*max(ref2,1e-30) and peak<=.01*max(maxref,1e-30),steps=index,seconds=1.,protocol='filtered_release',amplitude_mmhg=10.,
                        relative_trajectory_l2=float(np.sqrt(err2/max(ref2,1e-30))),peak_error_over_peak_reference=peak/max(maxref,1e-30),maximum_nodal_error_mm=maximum_node_error,minimum_FEM_jacobian=minimum_j,
                        full_nonlinear_FEM_seconds=full_time,reduced_nonlinear_and_reconstruction_seconds=rom_time)
                    (EXT/(tag+'_first_cycle.json')).write_text(json.dumps(first,indent=2),encoding='utf-8')
        if engine_digest()!=engine or hashlib.sha256(Path(__file__).read_bytes()).hexdigest()!=protocol_sha:raise RuntimeError('Implementation changed while reference was running')
        if backend=='gpu' and hashlib.sha256(b''.join((CODE/'src'/f).read_bytes() for f in gpu_files)).hexdigest()!=gpu_sha:raise RuntimeError('GPU implementation changed during reference run')
        report=dict(definition,state='complete',steps=nstep,seconds=cycles,full_nonlinear_FEM_seconds=full_time,
            reduced_nonlinear_and_reconstruction_seconds=rom_time,elapsed_wall_seconds=time.perf_counter()-start,
            minimum_FEM_jacobian=minimum_j,relative_trajectory_l2=float(np.sqrt(err2/max(ref2,1e-30))) if compare_rom else None,
            peak_error_over_peak_reference=peak/max(maxref,1e-30) if compare_rom else None,maximum_nodal_error_mm=maximum_node_error if compare_rom else None,
            cycles_report=cycles_report,history=history,passed=minimum_j>0 and (not compare_rom or (err2<=.01**2*max(ref2,1e-30) and peak<=.01*max(maxref,1e-30) and all(c['relative_trajectory_l2']<=.01 for c in cycles_report))))
        np.savez_compressed(EXT/(name+'_fields.npz'),rest=rest,tets=tets,faces=faces,fixed=fixed,mass=reference.mass,times=np.asarray(sample_times),displacements=np.asarray(sample_u),signature=signature)
        report_path.write_text(json.dumps(report,indent=2),encoding='utf-8');return report
    except Exception as exc:
        definition.update(state='failed',passed=False,error=str(exc),last_completed_step=index-1,history=history)
        report_path.write_text(json.dumps(definition,indent=2),encoding='utf-8');raise
    finally:reference.close()


def main():
    p=argparse.ArgumentParser();p.add_argument('--patient',type=int,default=15);p.add_argument('--cycles',type=int,default=5)
    p.add_argument('--dt',type=float,default=1/240);p.add_argument('--level',type=int,default=0);p.add_argument('--preconditioner',choices=('amg','lu','gpu_diag','gpu_amg'),default='amg');p.add_argument('--backend',choices=('cpu','gpu'),default='cpu');p.add_argument('--label',default='');a=p.parse_args()
    if a.cycles<1 or a.dt<=0 or abs(round(1/a.dt)*a.dt-1)>1e-12 or abs(round(.05/a.dt)*a.dt-.05)>1e-12:raise ValueError('Time grid must resolve common sample times exactly')
    result=run(a.patient,a.cycles,a.dt,a.level,a.preconditioner,a.backend,label=a.label);print(json.dumps({k:v for k,v in result.items() if k!='history'}),flush=True)


if __name__=='__main__':main()
