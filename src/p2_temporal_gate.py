"""Full P2 time refinement, before ROM construction, with disk-backed traces.

The 960-Hz trajectory is a refined numerical reference, not continuum truth.
All 240 common physical times of a one-second load/release are compared.
"""
import gc, hashlib, json, time
import numpy as np
from scipy.sparse.linalg import LinearOperator,gmres
from .project import CODE
from .p2_spatial_campaign import NEW, implementation_digest,relative_change
from .p2_solver_backend import QualifiedQuadraticDynamic as QuadraticDynamic
from .patient_reduced import pressure_protocol
from .vtk_loader import MMHG_TO_PA


def digest():
    return hashlib.sha256((implementation_digest()+''.join(
        hashlib.sha256((CODE/'src'/p).read_bytes()).hexdigest()
        for p in ('p2_dynamic.py','p2_temporal_gate.py','p2_solver_backend.py',
                  'p2_gpu_tangent.py','p2_gpu_qualification.py','p2_gpu_cycle_audit.py','gpu_cuda_runtime.py',
                  'patient_reduced.py','vtk_loader.py'))).encode()).hexdigest()


def streamed_backend_digest():
    """Return the streamed-GPU digest only when its qualification receipt is current."""
    try:record=json.loads((NEW/'P2_streamed_GPU_qualification.json').read_text(encoding='utf-8'))
    except (OSError,ValueError):return None
    from .p2_streamed_gpu import digest as streamed_digest
    current=streamed_digest()
    return current if record.get('passed') is True and record.get('implementation_sha256')==current else None


def make_reference(args,hz,streamed):
    if not streamed:return QuadraticDynamic(*args,dt=1/hz)
    from .p2_p_multigrid import dynamic_reference
    from .p2_streamed_gpu import attach
    reference=dynamic_reference(*args,dt=1/hz)
    accelerator=attach(reference);reference.close=accelerator.close
    reference.backend_selection_reason='current_streamed_GPU_qualification_receipt'
    return reference


def decision(errors, reference_norm2):
    coarse, middle = errors
    return bool(reference_norm2 > 1e-24 and np.isfinite(errors).all()
                and 0 <= middle < coarse <= .01)


def advance_pressure_only_reference(reference,pressure):
    # StVK, zero initial stress, no body/contact forces: at p=0 and u=v=0,
    # the full implicit FEM equation is identically zero and F=I, J=1.
    # Use exact equality so a moving or deformed unloaded artery is never skipped.
    if pressure==0. and not np.any(reference.u) and not np.any(reference.v):
        return {'relative_force_residual':0.,'absolute_force_residual_N':0.,
            'minimum_quadrature_jacobian':1.,'newton_iterations':0,'matvecs':0,'wall_seconds':0.,
            'exact_unloaded_rest_solution':True}
    return reference.advance(pressure)


def check_reference_solver_precision(reference,original,pressure,refinement_change):
    """Polish the borderline static field without modifying its saved artifact.

    The triangle bound relates two computed fields on the same P2 grid. It is
    not an error bound to an unknown continuum solution.
    """
    b=reference.backend;value=original.copy();free=reference.free
    for iteration in range(12):
        _,gradient,j=b.evaluate(value,pressure);residual=gradient.ravel()[free].copy()
        absolute=float(np.linalg.norm(residual));scale=max(float(np.linalg.norm(b.external.ravel()[free])),1e-8)
        relative=absolute/scale
        if (relative<=1e-10 or absolute<=1e-12) and j.min()>0:break
        def action(vector):
            reference.direction.ravel()[free]=vector
            return b.tangent(reference.direction).ravel()[free].copy()
        delta,info=gmres(LinearOperator(reference.shape,matvec=action,dtype=float),-residual,
            M=reference.pre,rtol=1e-4,atol=0,restart=50,maxiter=30)
        if info:raise RuntimeError('Static reference precision correction did not converge')
        fraction=1.
        while fraction>=1/8192:
            trial=value.copy();trial.ravel()[free]+=fraction*delta
            _,next_gradient,next_j=b.evaluate(trial,pressure)
            if np.linalg.norm(next_gradient.ravel()[free])<absolute and np.isfinite(next_j).all() and next_j.min()>0:break
            fraction*=.5
        if fraction<1/8192:raise RuntimeError('Static reference precision line search failed')
        value=trial
    else:raise RuntimeError('Static reference precision Newton limit')
    correction=relative_change(b,original,value)
    bound=(refinement_change+correction)/(1-correction) if correction<1 else float('inf')
    return {'state':'complete','passed':bool(bound<=.01 and (relative<=1e-10 or absolute<=1e-12) and j.min()>0),
        'relative_force_residual':relative,'absolute_force_residual_N':absolute,
        'minimum_quadrature_jacobian':float(j.min()),'newton_corrections':iteration,
        'relative_volume_L2_solver_correction':correction,'original_refinement_change':refinement_change,
        'computed_field_refinement_triangle_bound':bound,'continuum_error_bound_claimed':False,
        'source_artifact_modified':False}


def run():
    NEW.mkdir(exist_ok=True)
    path=NEW/'patient52_P2_time_convergence.json'
    spatial_path=NEW/'patient52_P2_spatial_convergence.json'
    spatial=json.loads(spatial_path.read_text(encoding='utf-8'))
    from .p2_spatial_requalification import accepted_spatial
    current=spatial.get('state')=='complete' and spatial.get('passed') and spatial.get('implementation_sha256')==implementation_digest()
    if not (current or accepted_spatial(spatial,NEW)):
        return {'state':'blocked_by_spatial_convergence','passed':False}
    artifact=NEW/f"patient52_P2_level{spatial['current_level']}.npz"
    source=hashlib.sha256(artifact.read_bytes()).hexdigest()
    # Checkpoints from different linear-solver paths must never be mixed.
    streamed=streamed_backend_digest()
    signature=hashlib.sha256((digest()+source+(streamed or '')).encode()).hexdigest()
    old=json.loads(path.read_text(encoding='utf-8')) if path.exists() else {}
    if old.get('signature')==signature and old.get('state')=='complete':return old
    result={'state':'running','passed':False,'signature':signature,
            'source_reference_sha256':source,'implementation_sha256':digest(),
            'rates_hz':[240,480,960],'seconds':1.,'common_times':240,
            'protocol':'filtered_release','threshold':.01,
            'norm':'consistent-mass volume trajectory L2',
            'requires_decreasing_change':True,'continuum_error_bound_claimed':False,'solver_backends':{},
            'streamed_GPU_sha256':streamed,
        'analytically_solved_rest_steps_by_rate':{},'minimum_quadrature_jacobian_by_rate':{}}
    def save():
        temp=path.with_suffix('.tmp');temp.write_text(json.dumps(result,indent=2),encoding='utf-8');temp.replace(path)
    save()
    with np.load(artifact) as data:
        args=tuple(data[k] for k in ('corner_rest','corner_tets','corner_faces','corner_fixed'))
    started=time.perf_counter()
    for hz in (240,480,960):
        checkpoint=NEW/f'patient52_P2_time_{hz}_checkpoint.npz'
        trace_path=NEW/f'patient52_P2_time_{hz}.npy'
        reference=make_reference(args,hz,streamed)
        result['solver_backends'][str(hz)]={'backend':getattr(reference,'solver_backend','test_reference'),
            'selection_reason':getattr(reference,'backend_selection_reason','test_reference')};save()
        if hz==240:
            worst=max(spatial['cases'][-1]['pressure_cases'],key=lambda r:r['relative_volume_L2_change'])
            with np.load(artifact) as data:
                load_index=int(np.flatnonzero(np.isclose(data['pressures'],worst['pressure_mmhg'],rtol=0,atol=1e-12))[0])
                original=data['displacements'][load_index].copy()
            result['reference_solver_precision']=check_reference_solver_precision(reference,original,
                worst['pressure_mmhg']*MMHG_TO_PA,worst['relative_volume_L2_change'])
            result['reference_solver_precision']['pressure_mmhg']=worst['pressure_mmhg'];save();del original
            print(json.dumps({'stage':'reference_solver_precision',**result['reference_solver_precision']}),flush=True)
            if not result['reference_solver_precision']['passed']:
                result.update(state='blocked_by_reference_solver_precision',passed=False);save();reference.close();return result
        index=0;minimum=1.;resume=False;analytical_rest_steps=0
        if checkpoint.exists() and trace_path.exists():
            with np.load(checkpoint) as data:
                if str(data['signature'])==signature:
                    index=int(data['index']);reference.u=data['u'];reference.v=data['v']
                    minimum=float(data['minimum']);resume=True
                    analytical_rest_steps=int(data['analytical_rest_steps'])
        trace=np.lib.format.open_memmap(trace_path,mode='r+' if resume else 'w+',
                                       dtype='float64',shape=(240,len(reference.free)))
        factor=hz//240;result.update(active_rate_hz=hz,completed_steps=index);save()
        result['analytically_solved_rest_steps_by_rate'][str(hz)]=analytical_rest_steps
        for step in range(index+1,hz+1):
            record=advance_pressure_only_reference(reference,10*MMHG_TO_PA*pressure_protocol(step/hz,'filtered_release'))
            analytical_rest_steps+=int(record.get('exact_unloaded_rest_solution',False))
            minimum=min(minimum,record['minimum_quadrature_jacobian'])
            if step%factor==0:trace[step//factor-1]=reference.u
            if step%(24*factor)==0:
                trace.flush()
                temporary=checkpoint.with_name(checkpoint.stem+'_temporary.npz')
                np.savez_compressed(temporary,signature=signature,index=step,u=reference.u,v=reference.v,minimum=minimum,
                    analytical_rest_steps=analytical_rest_steps)
                temporary.replace(checkpoint)
                result['analytically_solved_rest_steps_by_rate'][str(hz)]=analytical_rest_steps
                result.update(completed_steps=step,minimum_quadrature_jacobian=minimum);save()
                print(json.dumps({'stage':'P2_time_refinement','rate_hz':hz,'completed_steps':step}),flush=True)
        del trace
        result['minimum_quadrature_jacobian_by_rate'][str(hz)]=minimum
        if hz==960:
            traces=[np.load(NEW/f'patient52_P2_time_{rate}.npy',mmap_mode='r') for rate in (240,480,960)]
            sums=np.zeros(3);field=np.zeros_like(reference.full)
            for i in range(240):
                for k in range(3):
                    field[:]=0
                    field.ravel()[reference.free]=traces[k][i]-traces[2][i] if k<2 else traces[2][i]
                    sums[k]+=float(np.sum(field*reference.backend.mass_action(field,density=1.)))
            errors=np.sqrt(np.maximum(sums[:2],0)/max(sums[2],1e-30))
            global_minimum=min(result['minimum_quadrature_jacobian_by_rate'].values())
            result.update(relative_trajectory_L2_to_960=errors.tolist(),reference_norm2=float(sums[2]),
                          passed=decision(errors,sums[2]) and global_minimum>0,minimum_quadrature_jacobian=global_minimum)
            del traces,field
        getattr(reference,'close',lambda:None)()
        del reference;gc.collect()
    if digest()!=result['implementation_sha256'] or streamed_backend_digest()!=streamed:
        raise RuntimeError('P2 temporal implementation changed during validation')
    result.update(state='complete',elapsed_wall_seconds=time.perf_counter()-started);save()
    return result


if __name__=='__main__':
    print(json.dumps(run()),flush=True)
