"""Build and validate only from an accepted spatial reference; no runtime promotion.

Static snapshots are training data. The 3.5/8.75-mmHg static checks and five
full-FEM dynamic cycles are reported separately, using the same P2 equations.
"""
import hashlib,json,time
from pathlib import Path
import numpy as np
from .project import CODE
from .p2_spatial_campaign import NEW,implementation_digest,relative_change
from .p2_reduced import mass_orthogonal_basis,dynamic_load_vectors,polynomial
from .nonlinear_reduced import evaluate,step
from .patient_reduced import pressure_protocol
from .vtk_loader import MMHG_TO_PA
from .p2_temporal_gate import (run as verify_time_convergence,digest as temporal_digest,advance_pressure_only_reference,
    streamed_backend_digest,make_reference)
from .p2_spatial_requalification import accepted_spatial


def candidate_digest():
    return hashlib.sha256((implementation_digest()+''.join(hashlib.sha256((CODE/'src'/p).read_bytes()).hexdigest()
        for p in ('p2_dynamic.py','p2_reduced.py','p2_candidate_run.py','p2_temporal_gate.py','p2_spatial_requalification.py',
                  'p2_solver_backend.py','p2_gpu_tangent.py','p2_gpu_qualification.py','p2_gpu_cycle_audit.py','gpu_cuda_runtime.py',
                  'nonlinear_reduced.py','patient_reduced.py','vtk_loader.py'))+(streamed_backend_digest() or '')).encode()).hexdigest()


def reusable_first_cycle(temporal,streamed,size):
    """The 240-Hz time-refinement run is the same full-FEM cycle as dynamic cycle 1.

    Both start at rest and use 10 mmHg filtered_release with dt=1/240; the
    protocol is zero at t=0 and t=1, so step 240 of either run has p=0.
    """
    trace=NEW/'patient52_P2_time_240.npy'
    if not (streamed and temporal.get('streamed_GPU_sha256')==streamed and trace.exists()):return None
    data=np.load(trace,mmap_mode='r')
    return data if data.shape==(240,size) else None


def full_static(reference,pressure,initial):
    # Restart-50 GMRES stores 50 full-length vectors (1.4 GB on patient 52);
    # the recycled 12-column LGMRES keeps the same tolerances and work ceiling.
    from . import p2_reference
    previous=p2_reference.gmres
    try:
        p2_reference.gmres=getattr(reference,'linear_solver',previous)
        return reference.solve(pressure,initial)
    finally:p2_reference.gmres=previous


def static_coordinates(model,scale,initial):
    q=initial.copy()
    for _ in range(40):
        _,g,h,f,j=evaluate(q,model);r=g-scale*f;norm=np.linalg.norm(r)
        if norm<=1e-9*max(np.linalg.norm(scale*f),1e-12):return q
        delta=np.linalg.solve(h-scale*j,-r);fraction=1.
        while fraction>=1/8192:
            trial=q+fraction*delta;_,ng,_,nf,_=evaluate(trial,model)
            if np.linalg.norm(ng-scale*nf)<norm:break
            fraction*=.5
        if fraction<1/8192:raise RuntimeError('P2 reduced static line search failed')
        q=trial
    raise RuntimeError('P2 reduced static Newton limit')


def run(cycles=5):
    if not isinstance(cycles,int) or cycles<5:raise ValueError('At least five continuous cycles are required')
    NEW.mkdir(exist_ok=True);path=NEW/'patient52_P2_candidate_validation.json';source=NEW/'patient52_P2_spatial_convergence.json'
    spatial=json.loads(source.read_text(encoding='utf-8'))
    if not accepted_spatial(spatial,NEW):
        result={'state':'blocked_by_spatial_convergence','passed':False,'runtime_promoted':False}
        path.write_text(json.dumps(result,indent=2),encoding='utf-8');return result
    streamed=streamed_backend_digest()
    if not streamed:
        result={'state':'blocked_by_stale_streamed_GPU_qualification','passed':False,'runtime_promoted':False}
        path.write_text(json.dumps(result,indent=2),encoding='utf-8');return result
    temporal=verify_time_convergence()
    if temporal.get('state')!='complete' or not temporal.get('passed'):
        result={'state':'blocked_by_time_convergence','passed':False,'runtime_promoted':False,'time_convergence':temporal}
        path.write_text(json.dumps(result,indent=2),encoding='utf-8');return result
    digest=candidate_digest();level=spatial['current_level'];artifact=NEW/f'patient52_P2_level{level}.npz'
    source_sha=hashlib.sha256(artifact.read_bytes()).hexdigest()
    if temporal.get('source_reference_sha256')!=source_sha or temporal.get('implementation_sha256')!=temporal_digest():
        result={'state':'blocked_by_time_reference_mismatch','passed':False,'runtime_promoted':False}
        path.write_text(json.dumps(result,indent=2),encoding='utf-8');return result
    try:previous=json.loads(path.read_text(encoding='utf-8'))
    except (OSError,ValueError):previous={}
    result={'state':'building','passed':False,'spatial_reference_level':level,'spatial_implementation_sha256':spatial['implementation_sha256'],
        'implementation_sha256':digest,'streamed_GPU_sha256':streamed,'source_reference_sha256':source_sha,'runtime_promoted':False,'candidate_is_not_the_published_model':True,
        'mass':'consistent_P2','pressure':'current_area','young_pa':206000.,'poisson':.45,'dt_seconds':1/240,'rate_per_second':5.,
        'training_static_pressures_mmhg':[1,2.5,5,7.5,10],'heldout_static_pressures_mmhg':[3.5,8.75],'dynamic_cycles':cycles,
        'time_convergence':temporal}
    def save():path.write_text(json.dumps(result,indent=2),encoding='utf-8')
    save()
    with np.load(artifact) as data:
        args=tuple(data[k] for k in ('corner_rest','corner_tets','corner_faces','corner_fixed'))
        training=data['displacements']
    started=time.perf_counter()
    reference=make_reference(args,240,streamed);b=reference.backend;del args
    result.update(solver_backend=reference.solver_backend,backend_selection_reason=reference.backend_selection_reason,
        reference_setup_seconds=time.perf_counter()-started);save()
    print(json.dumps({'stage':'P2_candidate_reference_ready','seconds':result['reference_setup_seconds']}),flush=True)
    model_path=NEW/'patient52_P2_reduced_candidate.npz';metadata=NEW/'patient52_P2_candidate_build.json'
    signature=hashlib.sha256((digest+source_sha).encode()).hexdigest()
    dynamic_signature=hashlib.sha256((signature+str(cycles)).encode()).hexdigest()
    cached=json.loads(metadata.read_text(encoding='utf-8')) if metadata.exists() else {}
    if cached.get('signature')==signature and model_path.exists() and cached.get('model_sha256')==hashlib.sha256(model_path.read_bytes()).hexdigest():
        with np.load(model_path) as data:phi=data['shapes'];model={k:data[k] for k in ('k','cubic','quartic','f0','f1','f2')}
    else:
        started=time.perf_counter();vectors=list(training)+dynamic_load_vectors(reference)
        result['dynamic_load_vector_seconds']=time.perf_counter()-started;save()
        print(json.dumps({'stage':'P2_candidate_load_vectors','seconds':result['dynamic_load_vector_seconds']}),flush=True)
        started=time.perf_counter();phi=mass_orthogonal_basis(b,vectors);del vectors;model=polynomial(b,phi)
        result['basis_and_polynomial_seconds']=time.perf_counter()-started;save()
        np.savez_compressed(model_path,shapes=phi,**model)
        metadata.write_text(json.dumps({'signature':signature,'model_sha256':hashlib.sha256(model_path.read_bytes()).hexdigest(),
            'rank':phi.shape[1],'basis_from_static_snapshots_and_predeclared_linear_operator_shifts':True,
            'basis_fitted_to_heldout_dynamic_trajectory':False},indent=2),encoding='utf-8')
    rank=phi.shape[1];result.update(state='static_validation',rank=rank,model_sha256=hashlib.sha256(model_path.read_bytes()).hexdigest());save()
    print(json.dumps({'stage':'P2_candidate_built','rank':rank}),flush=True)
    static=[]
    if (previous.get('implementation_sha256')==digest and previous.get('model_sha256')==result['model_sha256']
            and len(previous.get('static_checks',[]))==2):
        static=previous['static_checks'];result['static_checks']=static;save()
    for pressure in (3.5,8.75)[len(static):]:
        initial=training[-1]*(pressure/10);full,metrics=full_static(reference,pressure*MMHG_TO_PA,initial)
        q0=phi.T@b.mass_action(initial).ravel();q=static_coordinates(model,pressure/10,q0);field=(phi@q).reshape(-1,3)
        error=relative_change(b,full,field);_,g,j=b.evaluate(field,pressure*MMHG_TO_PA)
        residual=float(np.linalg.norm(g.ravel()[reference.free])/np.linalg.norm(b.external.ravel()[reference.free]))
        static.append({'pressure_mmhg':pressure,'relative_volume_L2':error,'full_force_residual':residual,'minimum_quadrature_jacobian':float(j.min()),
            'passed':bool(error<=.01 and residual<=.01 and j.min()>0),'full_FEM':metrics})
        result['static_checks']=static;save()
        print(json.dumps({'stage':'P2_candidate_static','pressure_mmhg':pressure,'error':error,'residual':residual}),flush=True)
    if not all(r['passed'] for r in static):
        result.update(state='static_validation_failed');save();reference.close();return result
    result['state']='dynamic_validation';save();q=np.zeros(rank);velocity=q.copy();dt=reference.dt
    mass_phi=np.column_stack([b.mass_action(phi[:,i].reshape(-1,3)).ravel() for i in range(rank)])
    sums=np.zeros(6);per_cycle=[];records=[];begin=1;checkpoint=NEW/'patient52_P2_candidate_dynamic_checkpoint.npz'
    minimum=1.;maximum_loaded=0.;cycle_error=cycle_reference=0.
    if checkpoint.exists():
        with np.load(checkpoint) as data:
            if str(data['signature'])==dynamic_signature:
                q=data['q'];velocity=data['velocity'];reference.u=data['u'];reference.v=data['v'];sums=data['sums'];begin=int(data['index'])+1
                per_cycle=json.loads(str(data['cycles']));records=json.loads(str(data['records']))
                minimum,maximum_loaded,cycle_error,cycle_reference=data['extra']
    first_cycle=reusable_first_cycle(temporal,streamed,len(reference.free)) if begin<=240 else None
    result['first_cycle_full_FEM_source']='patient52_P2_time_240.npy' if first_cycle is not None else 'recomputed';save()
    started=time.perf_counter()
    for index in range(begin,cycles*240+1):
        cycle=(index-1)//240;amplitude=(10.,10.,3.5,8.75,5.)[cycle%5]
        scale=amplitude/10*pressure_protocol((index%240)*dt,'filtered_release');pressure=10*MMHG_TO_PA*scale
        if first_cycle is not None and index<=240:
            reference.u=np.array(first_cycle[index-1])
            reference.v=(reference.u-(np.array(first_cycle[index-2]) if index>1 else 0.))/dt
            metrics={'reused_from_time_convergence_trace':True,
                'minimum_quadrature_jacobian':temporal['minimum_quadrature_jacobian_by_rate']['240']}
        else:metrics=advance_pressure_only_reference(reference,pressure)
        full=reference.displacement();old=q.copy();oldv=velocity.copy()
        q,velocity,_=step(q,velocity,scale,model,dt,5.);field=(phi@q).reshape(-1,3);delta=field-full
        err=float(np.sum(delta*b.mass_action(delta)));ref=float(np.sum(full*b.mass_action(full)))
        sums[0]+=err;sums[1]+=ref;sums[2]=max(sums[2],err);sums[3]=max(sums[3],ref);cycle_error+=err;cycle_reference+=ref
        _,g,j=b.evaluate(field,pressure);inertia=(mass_phi@(q-old-np.exp(-5*dt)*dt*oldv)/dt**2).reshape(-1,3)
        residual=float(np.linalg.norm((g+inertia).ravel()[reference.free]));external=float(np.linalg.norm(b.external.ravel()[reference.free]))
        force_scale=external+float(np.linalg.norm(inertia.ravel()[reference.free]));sums[4]+=residual**2;sums[5]+=force_scale**2
        minimum=min(minimum,float(j.min()),metrics['minimum_quadrature_jacobian'])
        if external>1e-8:maximum_loaded=max(maximum_loaded,residual/max(force_scale,1e-8))
        if index%24==0:records.append({'step':index,'reference':metrics,'ROM_force_relative':residual/max(force_scale,1e-8)})
        if index%240==0:
            per_cycle.append({'cycle':cycle+1,'amplitude_mmhg':amplitude,'relative_volume_trajectory_L2':float(np.sqrt(cycle_error/max(cycle_reference,1e-30)))})
            cycle_error=cycle_reference=0.
            result.update(completed_cycles=cycle+1,cycles=per_cycle,relative_volume_trajectory_L2=float(np.sqrt(sums[0]/max(sums[1],1e-30))),minimum_quadrature_jacobian=minimum);save()
            print(json.dumps({'stage':'P2_candidate_dynamic','cycle':cycle+1,'error':per_cycle[-1]['relative_volume_trajectory_L2']}),flush=True)
        if index%24==0:
            temporary=checkpoint.with_name(checkpoint.stem+'_temporary.npz')
            np.savez_compressed(temporary,signature=dynamic_signature,index=index,q=q,velocity=velocity,u=reference.u,v=reference.v,sums=sums,
                extra=np.array([minimum,maximum_loaded,cycle_error,cycle_reference]),cycles=json.dumps(per_cycle),records=json.dumps(records))
            temporary.replace(checkpoint)
            result.update(completed_steps=index);save()
            print(json.dumps({'stage':'P2_candidate_dynamic_step','completed_steps':index,'wall_seconds':time.perf_counter()-started}),flush=True)
    error=float(np.sqrt(sums[0]/max(sums[1],1e-30)));peak=float(np.sqrt(sums[2]/max(sums[3],1e-30)));force=float(np.sqrt(sums[4]/max(sums[5],1e-30)))
    passed=bool(error<=.01 and peak<=.01 and force<=.01 and maximum_loaded<=.01 and minimum>0 and all(r['relative_volume_trajectory_L2']<=.01 for r in per_cycle))
    if candidate_digest()!=digest:raise RuntimeError('P2 candidate implementation changed during validation')
    result.update(state='complete',passed=passed,relative_volume_trajectory_L2=error,peak_volume_error_ratio=peak,
        force_trajectory_relative_L2=force,maximum_loaded_force_residual=maximum_loaded,minimum_quadrature_jacobian=minimum,
        all_time_steps_compared_to_full_FEM=True,steps=cycles*240,cycles=per_cycle,dynamic_wall_seconds_current_segment=time.perf_counter()-started,
        ready_for_runtime_integration=passed,runtime_promoted=False);save();reference.close();return result


if __name__=='__main__':
    try:
        result=run();print(json.dumps({'state':result['state'],'passed':result['passed'],'runtime_promoted':False}),flush=True)
    except Exception as exc:
        path=NEW/'patient52_P2_candidate_validation.json';result=json.loads(path.read_text(encoding='utf-8')) if path.exists() else {}
        result.update(state='failed',passed=False,runtime_promoted=False,error=str(exc));path.write_text(json.dumps(result,indent=2),encoding='utf-8');raise
