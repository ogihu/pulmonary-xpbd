"""Patient-parameterised P2 reference pipeline: P1 baseline -> nested spatial -> time refinement -> ROM candidate.

Equations, thresholds and acceptance rules are those of the patient-52 scripts, whose functions are
imported unchanged; only the geometry source and file locations are parameters. All outputs of one
run live in 11_convergence_rebuild/patient_pipeline/<tag>/. Each stage is a worker inside an OS job
with a commit limit; the supervisor starts the next stage only after normal exit, a complete and
passed stage record with the current implementation digest, intact output files, and free resources.

  python -m src.p2_patient_pipeline --tag patient9                 # all stages
  python -m src.p2_patient_pipeline --tag smoke_tube               # code check on the small tube
"""
import argparse,gc,hashlib,json,os,subprocess,sys,time,traceback,uuid
from datetime import datetime,timezone
from pathlib import Path

CODE=Path(__file__).resolve().parents[1]
NEW=CODE.parent/'03_분석결과'/'11_convergence_rebuild'
PIPELINE=NEW/'patient_pipeline'
LOCK=NEW.parent/'10_extended_verification'/'validation_workload.lock'
STAGES=('p1','spatial','time','candidate')
RECORDS={'p1':'P1_baseline.json','spatial':'P2_spatial_convergence.json','time':'P2_time_convergence.json',
    'candidate':'P2_candidate_validation.json'}
RATES=(240,480,960)


def utc():return datetime.now(timezone.utc).isoformat()


def write(path,data):
    temporary=path.with_suffix('.tmp');temporary.write_text(json.dumps(data,indent=2),encoding='utf-8')
    for attempt in range(40):
        try:temporary.replace(path);return
        except PermissionError:
            if attempt==39:raise
            time.sleep(.05)


def read(path):
    try:return json.loads(path.read_text(encoding='utf-8'))
    except (OSError,ValueError):return {}


def file_sha(path):
    """Streamed SHA-256; trajectory files are several GB."""
    digest=hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda:handle.read(1<<24),b''):digest.update(block)
    return digest.hexdigest()


def pipeline_digest():
    from .p2_candidate_run import candidate_digest
    own=b''.join((CODE/'src'/name).read_bytes() for name in
        ('p2_patient_pipeline.py','full_mesh_convergence.py','fast_fem_solver.py','p2_streamed_gpu.py','p2_p_multigrid.py'))
    return hashlib.sha256((candidate_digest()+hashlib.sha256(own).hexdigest()).encode()).hexdigest()


def strict(tag):return not tag.startswith(('smoke','check'))


NONSTRICT_STATES=('complete','refinement_limit','partial')


def accepted(record,digest,tag,extra_states=()):
    """Upstream stage usable: same implementation, complete, and passed (smoke/check runs only need completion)."""
    if record.get('implementation_sha256')!=digest:return False
    if strict(tag):return record.get('state')=='complete' and record.get('passed') is True
    return record.get('state') in ('complete',)+tuple(extra_states)


def level_source(tag,folder,a,digest):
    """(artifact, sha256, spatial record) of the spatial level used downstream, or None if not usable.

    Check runs may read a signed case read-only (--reference-case) to compare this code with its stored results."""
    if a.reference_case:
        if strict(tag):raise ValueError('--reference-case is only for check runs')
        candidate=read(NEW/f'{a.reference_case}_P2_candidate_validation.json');spatial=read(NEW/f'{a.reference_case}_P2_spatial_convergence.json')
        artifact=NEW/f"{a.reference_case}_P2_level{candidate['spatial_reference_level']}.npz";sha=file_sha(artifact)
        if sha!=candidate['source_reference_sha256']:raise RuntimeError('Reference-case level artifact differs from its candidate record')
        return artifact,sha,spatial
    spatial=read(folder/RECORDS['spatial'])
    if not accepted(spatial,digest,tag,('refinement_limit',)) or spatial.get('current_level',0)<1:return None
    artifact=folder/f"P2_level{spatial['current_level']}.npz";sha=file_sha(artifact)
    if sha!=spatial['artifact_sha256'].get(artifact.name):raise RuntimeError('Spatial level artifact differs from its record')
    return artifact,sha,spatial


def geometry(tag):
    import numpy as np,yaml
    if tag=='smoke_tube':
        from .tube_benchmark import tube
        rest,tets,_,faces,_=tube(sectors=8,layers=4);fixed=np.isclose(np.abs(rest[:,2]),.015);return rest,tets,faces[:,[0,2,1]],fixed
    for prefix in ('check_fail_','check_'):
        if tag.startswith(prefix):tag=tag[len(prefix):];break
    if not tag.startswith('patient'):raise ValueError('tag must be patient<N>, check_[fail_]patient<N> or smoke_tube')
    from .project_paths import dataset_root
    from .vtk_loader import build_xpbd_mesh
    root=dataset_root(CODE/'config.yaml',yaml.safe_load((CODE/'config.yaml').read_text(encoding='utf-8')))
    mesh=build_xpbd_mesh(root,int(tag[len('patient'):]))
    return mesh.rest_points_m,mesh.tets,mesh.pressure_triangles,mesh.fixed_mask


# ---------------------------------------------------------------- stages (worker side)

def stage_p1(tag,folder,a,progress):
    """Same static sweep and independent residual check as full_mesh_convergence (P1, 1-10 mmHg)."""
    import numpy as np
    from .fast_fem_solver import FullReference
    from .full_mesh_convergence import static_sweep
    path=folder/RECORDS['p1'];digest=pipeline_digest()
    result={'state':'running','passed':False,'tag':tag,'implementation_sha256':digest,'start_utc':utc(),
        'physics':'3D_StVK_current_area_pressure_10mmHg_zero_initial_stress','clinical_validation':False}
    write(path,result);started=time.perf_counter()
    rest,tets,faces,fixed=geometry(tag);progress(phase='P1_reference_setup')
    reference=FullReference(rest,tets,faces,fixed,dt=1.,preconditioner='amg' if len(rest)>50000 else 'lu')
    setup=time.perf_counter()-started;progress(phase='P1_static_sweep');solve_start=time.perf_counter()
    field,history,independent=static_sweep(reference);mass=reference.mass;volume=float(reference.backend.vol.sum());reference.close()
    solve=time.perf_counter()-solve_start;artifact=folder/'P1_level0.npz'
    np.savez_compressed(artifact,rest=rest,tets=tets,faces=faces,fixed=fixed,displacement=field,mass=mass)
    passed=bool(independent<=2e-6 and all(h['minimum_jacobian']>0 for h in history) and np.isfinite(field).all())
    result.update(state='complete',passed=passed,nodes=len(rest),elements=len(tets),pressure_triangles=len(faces),fixed_nodes=int(fixed.sum()),
        volume_m3=volume,history=history,independent_force_residual=independent,P1_sha256=file_sha(artifact),
        seconds={'reference_setup':setup,'static_sweep':solve,'total':time.perf_counter()-started},end_utc=utc())
    if pipeline_digest()!=digest:raise RuntimeError('Pipeline implementation changed during the P1 stage')
    write(path,result);return result


def stage_spatial(tag,folder,a,progress):
    """p2_spatial_campaign.run with the P1 source and outputs of this folder."""
    import numpy as np
    from .p2_reference import QuadraticReference,prolong
    from .p2_spatial_campaign import PRESSURES,relative_change,embed_linear
    from .fem_discretization import refine
    from .fast_fem_kernels import FastStVK
    from .vtk_loader import MMHG_TO_PA
    from .xpbd_solver import _add_pressure_forces
    digest=pipeline_digest();p1=read(folder/RECORDS['p1']);source=folder/'P1_level0.npz';path=folder/RECORDS['spatial']
    if not accepted(p1,digest,tag) or file_sha(source)!=p1.get('P1_sha256'):
        result={'state':'blocked_by_P1_baseline','passed':False,'implementation_sha256':digest};write(path,result);return result
    with np.load(source) as data:rest,tets,faces,fixed,linear=(data[k] for k in ('rest','tets','faces','fixed','displacement'))
    linear_backend=FastStVK(rest,tets,faces);_,residual,j=linear_backend.evaluate(linear,10*MMHG_TO_PA)
    external=np.zeros_like(rest);_add_pressure_forces(rest+linear,faces,10*MMHG_TO_PA,-1.,external);free=np.repeat(~fixed,3)
    initial_residual=float(np.linalg.norm(residual.ravel()[free])/np.linalg.norm(external.ravel()[free]))
    if initial_residual>2e-6 or j.min()<=0:raise RuntimeError('P1 baseline does not satisfy the stated problem')
    del linear_backend,residual,j,external
    rows=[];previous_backend=previous_fields=None;started=time.perf_counter();last_change=None;passed=False
    result={'state':'running','tag':tag,'cases':rows,'passed':False,'implementation_sha256':digest,'source_P1_sha256':p1['P1_sha256'],
        'source_P1_force_residual':initial_residual,'material_unchanged':True,'pressure_area_unchanged':True,'fixed_end_boundary_unchanged':True,
        'error_norm':'exact volume L2 of nested displacement fields, using consistent quadratic mass',
        'tested_pressures_mmhg':list(PRESSURES),'threshold':.01,'asymptotic_error_bound_claimed':False,'ROM_publication_permitted':False,
        'start_utc':utc()}
    def save():write(path,result)
    save()
    for level in range(a.max_level+1):
        if level:rest,tets,faces,fixed,_=refine(rest,tets,faces,fixed)
        estimated_nodes=2*len(rest)+len(tets)+len(faces)
        estimated_gb=(len(tets)*14*19*8+estimated_nodes*3500)/2**30
        if estimated_gb>a.memory_budget_gb:
            result.update(state='resource_limit',estimated_next_peak_GB=estimated_gb,memory_budget_GB=a.memory_budget_gb);save();break
        progress(phase='spatial_setup',level=level);level_start=time.perf_counter()
        solver=QuadraticReference(rest,tets,faces,fixed);backend=solver.backend;fields=[];pressure_rows=[]
        for k,pressure in enumerate(PRESSURES):
            progress(phase='spatial_solve',level=level,pressure_mmhg=pressure);solve_start=time.perf_counter()
            initial=prolong(previous_backend,previous_fields[k],backend) if previous_backend is not None else embed_linear(backend,linear)*(pressure/10)
            field,metrics=solver.solve(pressure*MMHG_TO_PA,initial=initial);fields.append(field)
            row={'pressure_mmhg':pressure,'wall_seconds':time.perf_counter()-solve_start,**metrics}
            if previous_backend is not None:row['relative_volume_L2_change']=relative_change(backend,field,initial)
            elif pressure==10.:row['relative_change_from_nested_P1']=relative_change(backend,field,embed_linear(backend,linear))
            pressure_rows.append(row);print(json.dumps({'tag':tag,'level':level,**row}),flush=True)
        maximum=max(r['relative_volume_L2_change'] for r in pressure_rows) if level else pressure_rows[-1]['relative_change_from_nested_P1']
        row={'level':level,'nodes':len(backend.rest),'elements':len(tets),'quadrature_points':len(tets)*14,
            'setup_seconds':solver.setup_seconds,'level_wall_seconds':time.perf_counter()-level_start,'pressure_cases':pressure_rows,
            'maximum_refinement_change':maximum,'change_decreased':last_change is None or maximum<last_change,'estimated_peak_GB':estimated_gb}
        rows.append(row);artifact=folder/f'P2_level{level}.npz'
        np.savez_compressed(artifact,corner_rest=rest,corner_tets=tets,corner_faces=faces,corner_fixed=fixed,
            rest=backend.rest,cells=backend.cells,faces=backend.faces,fixed=backend.fixed,pressures=np.array(PRESSURES),
            displacements=np.asarray(fields),implementation_sha256=digest)
        passed=level>=1 and maximum<=.01 and row['change_decreased']
        result.update(passed=passed,ROM_publication_permitted=passed,current_level=level,maximum_refinement_change=maximum,
            artifact_sha256={**result.get('artifact_sha256',{}),artifact.name:file_sha(artifact)});save()
        previous_backend=backend;previous_fields=fields;last_change=maximum
        del solver;gc.collect()
        for name in ('fs','ss','jac','u','g','out','external','buffer'):
            if hasattr(previous_backend,name):delattr(previous_backend,name)
        if passed:result['state']='complete';save();break
    else:result['state']='refinement_limit'
    if pipeline_digest()!=digest:raise RuntimeError('Pipeline implementation changed during the spatial stage')
    result.update(elapsed_wall_seconds=time.perf_counter()-started,passed=passed,ROM_publication_permitted=passed,end_utc=utc());save()
    return result


def stage_time(tag,folder,a,progress):
    """p2_temporal_gate.run with this folder's accepted spatial level; per-rate wall times are recorded."""
    import numpy as np
    from .p2_temporal_gate import (make_reference,advance_pressure_only_reference,check_reference_solver_precision,decision,
        streamed_backend_digest)
    from .patient_reduced import pressure_protocol
    from .vtk_loader import MMHG_TO_PA
    digest=pipeline_digest();path=folder/RECORDS['time'];found=level_source(tag,folder,a,digest)
    if found is None:
        result={'state':'blocked_by_spatial_convergence','passed':False,'implementation_sha256':digest};write(path,result);return result
    artifact,source,spatial=found
    if a.end_step and strict(tag):raise ValueError('--end-step is only for check runs')
    rates=(RATES[0],) if a.end_step else RATES
    streamed=streamed_backend_digest()
    if strict(tag) and not streamed:
        result={'state':'blocked_by_stale_streamed_GPU_qualification','passed':False,'implementation_sha256':digest};write(path,result);return result
    signature=hashlib.sha256((digest+source+(streamed or '')).encode()).hexdigest()
    old=read(path)
    if old.get('signature')==signature and old.get('state')=='complete':return old
    result={'state':'running','passed':False,'tag':tag,'signature':signature,'source_reference_sha256':source,'implementation_sha256':digest,
        'rates_hz':list(RATES),'seconds':1.,'common_times':240,'protocol':'filtered_release','threshold':.01,
        'norm':'consistent-mass volume trajectory L2','requires_decreasing_change':True,'continuum_error_bound_claimed':False,
        'solver_backends':{},'streamed_GPU_sha256':streamed,'analytically_solved_rest_steps_by_rate':{},'minimum_quadrature_jacobian_by_rate':{},
        'wall_seconds_by_rate':old.get('wall_seconds_by_rate',{}) if old.get('signature')==signature else {},
        'reference_setup_seconds_by_rate':{},'start_utc':utc()}
    def save():write(path,result)
    save()
    with np.load(artifact) as data:args=tuple(data[k] for k in ('corner_rest','corner_tets','corner_faces','corner_fixed'))
    started=time.perf_counter()
    for hz in rates:
        checkpoint=folder/f'P2_time_{hz}_checkpoint.npz';trace_path=folder/f'P2_time_{hz}.npy'
        progress(phase='time_reference_setup',rate_hz=hz);setup_start=time.perf_counter()
        reference=make_reference(args,hz,streamed)
        result['reference_setup_seconds_by_rate'][str(hz)]=time.perf_counter()-setup_start
        result['solver_backends'][str(hz)]={'backend':getattr(reference,'solver_backend','test_reference'),
            'selection_reason':getattr(reference,'backend_selection_reason','test_reference')};save()
        if hz==RATES[0]:
            worst=max(spatial['cases'][-1]['pressure_cases'],key=lambda r:r['relative_volume_L2_change'])
            with np.load(artifact) as data:
                load_index=int(np.flatnonzero(np.isclose(data['pressures'],worst['pressure_mmhg'],rtol=0,atol=1e-12))[0])
                original=data['displacements'][load_index].copy()
            progress(phase='reference_solver_precision')
            result['reference_solver_precision']=check_reference_solver_precision(reference,original,
                worst['pressure_mmhg']*MMHG_TO_PA,worst['relative_volume_L2_change'])
            result['reference_solver_precision']['pressure_mmhg']=worst['pressure_mmhg'];save();del original
            print(json.dumps({'stage':'reference_solver_precision',**result['reference_solver_precision']}),flush=True)
            if not result['reference_solver_precision']['passed'] and strict(tag):
                result.update(state='blocked_by_reference_solver_precision',passed=False);save();reference.close();return result
        index=0;minimum=1.;resume=False;analytical_rest_steps=0
        if checkpoint.exists() and trace_path.exists():
            with np.load(checkpoint) as data:
                if str(data['signature'])==signature:
                    index=int(data['index']);reference.u=data['u'];reference.v=data['v'];minimum=float(data['minimum']);resume=True
                    analytical_rest_steps=int(data['analytical_rest_steps'])
        trace=np.lib.format.open_memmap(trace_path,mode='r+' if resume else 'w+',dtype='float64',shape=(240,len(reference.free)))
        factor=hz//240;result.update(active_rate_hz=hz,completed_steps=index);save()
        result['analytically_solved_rest_steps_by_rate'][str(hz)]=analytical_rest_steps;segment_start=time.perf_counter()
        result.setdefault('resumed_from_step_by_rate',{})[str(hz)]=index;last=a.end_step or hz
        for step in range(index+1,last+1):
            progress(phase='time_step',rate_hz=hz,step=step)
            record=advance_pressure_only_reference(reference,10*MMHG_TO_PA*pressure_protocol(step/hz,'filtered_release'))
            analytical_rest_steps+=int(record.get('exact_unloaded_rest_solution',False))
            minimum=min(minimum,record['minimum_quadrature_jacobian'])
            if step%factor==0:trace[step//factor-1]=reference.u
            if step%(24*factor)==0 or step==last:
                trace.flush();temporary=checkpoint.with_name(checkpoint.stem+'_temporary.npz')
                np.savez_compressed(temporary,signature=signature,index=step,u=reference.u,v=reference.v,minimum=minimum,
                    analytical_rest_steps=analytical_rest_steps)
                temporary.replace(checkpoint)
                result['analytically_solved_rest_steps_by_rate'][str(hz)]=analytical_rest_steps
                result['wall_seconds_by_rate'][str(hz)]=result['wall_seconds_by_rate'].get(str(hz),0.)+time.perf_counter()-segment_start
                segment_start=time.perf_counter()
                result.update(completed_steps=step,minimum_quadrature_jacobian=minimum);save()
                print(json.dumps({'stage':'P2_time_refinement','rate_hz':hz,'completed_steps':step}),flush=True)
        del trace
        result['minimum_quadrature_jacobian_by_rate'][str(hz)]=minimum
        if a.end_step:
            reference.close();result.update(state='partial',end_step=a.end_step,elapsed_wall_seconds=time.perf_counter()-started,end_utc=utc(),
                trace_sha256={trace_path.name:file_sha(trace_path)});save();return result
        if hz==RATES[-1]:
            progress(phase='time_comparison')
            traces=[np.load(folder/f'P2_time_{rate}.npy',mmap_mode='r') for rate in RATES]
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
    if pipeline_digest()!=digest or streamed_backend_digest()!=streamed:raise RuntimeError('Implementation changed during the time stage')
    result.update(state='complete',elapsed_wall_seconds=time.perf_counter()-started,end_utc=utc(),
        trace_sha256={f'P2_time_{hz}.npy':file_sha(folder/f'P2_time_{hz}.npy') for hz in RATES});save()
    return result


def stage_candidate(tag,folder,a,progress):
    """p2_candidate_run.run with this folder's spatial and time records; five continuous cycles."""
    import numpy as np
    from .p2_reduced import mass_orthogonal_basis,dynamic_load_vectors,polynomial
    from .nonlinear_reduced import evaluate,step
    from .patient_reduced import pressure_protocol
    from .vtk_loader import MMHG_TO_PA
    from .p2_spatial_campaign import relative_change
    from .p2_temporal_gate import advance_pressure_only_reference,streamed_backend_digest,make_reference
    from .p2_candidate_run import full_static,static_coordinates
    cycles=a.cycles;digest=pipeline_digest();path=folder/RECORDS['candidate']
    streamed=streamed_backend_digest()
    def blocked(state,**extra):
        result={'state':state,'passed':False,'runtime_promoted':False,'implementation_sha256':digest,**extra};write(path,result);return result
    if a.end_step and strict(tag):raise ValueError('--end-step is only for check runs')
    found=level_source(tag,folder,a,digest)
    if found is None:return blocked('blocked_by_spatial_convergence')
    artifact,source_sha,spatial=found
    if strict(tag) and not streamed:return blocked('blocked_by_stale_streamed_GPU_qualification')
    if a.reference_case:
        from .p2_gate import stored_histories
        problems=stored_histories(int(a.reference_case[len('patient'):]))
        if problems:return blocked('blocked_by_reference_case_histories',problems=problems)
        temporal=read(NEW/f'{a.reference_case}_P2_time_convergence.json');trace=NEW/f'{a.reference_case}_P2_time_240.npy';trace_ok=True
    else:
        temporal=read(folder/RECORDS['time']);trace=folder/'P2_time_240.npy'
        if not accepted(temporal,digest,tag):return blocked('blocked_by_time_convergence')
        trace_ok=trace.exists() and file_sha(trace)==temporal.get('trace_sha256',{}).get(trace.name)
    level=int(artifact.stem.rsplit('level',1)[1])
    if temporal.get('source_reference_sha256')!=source_sha or temporal.get('streamed_GPU_sha256')!=streamed:return blocked('blocked_by_time_reference_mismatch')
    previous=read(path)
    result={'state':'building','passed':False,'tag':tag,'spatial_reference_level':level,'implementation_sha256':digest,'streamed_GPU_sha256':streamed,
        'source_reference_sha256':source_sha,'runtime_promoted':False,'candidate_is_not_the_published_model':True,
        'mass':'consistent_P2','pressure':'current_area','young_pa':206000.,'poisson':.45,'dt_seconds':1/240,'rate_per_second':5.,
        'training_static_pressures_mmhg':[1,2.5,5,7.5,10],'heldout_static_pressures_mmhg':list(a.static_pressures),'dynamic_cycles':cycles,
        'reference_case_read_only':a.reference_case,
        'time_convergence_signature':temporal.get('signature'),'start_utc':utc()}
    def save():write(path,result)
    save()
    with np.load(artifact) as data:
        args=tuple(data[k] for k in ('corner_rest','corner_tets','corner_faces','corner_fixed'));training=data['displacements']
    progress(phase='candidate_reference_setup');started=time.perf_counter()
    reference=make_reference(args,240,streamed);b=reference.backend;del args
    result.update(solver_backend=getattr(reference,'solver_backend',None),backend_selection_reason=getattr(reference,'backend_selection_reason',None),
        reference_setup_seconds=time.perf_counter()-started);save()
    model_path=folder/'P2_reduced_candidate.npz';metadata=folder/'P2_candidate_build.json'
    signature=hashlib.sha256((digest+source_sha).encode()).hexdigest()
    dynamic_signature=hashlib.sha256((signature+str(cycles)).encode()).hexdigest()
    cached=read(metadata)
    if cached.get('signature')==signature and model_path.exists() and cached.get('model_sha256')==file_sha(model_path):
        with np.load(model_path) as data:phi=data['shapes'];model={k:data[k] for k in ('k','cubic','quartic','f0','f1','f2')}
        result.update({k:cached[k] for k in ('dynamic_load_vector_seconds','basis_and_polynomial_seconds') if k in cached})
    else:
        progress(phase='candidate_load_vectors');started=time.perf_counter();vectors=list(training)+dynamic_load_vectors(reference)
        result['dynamic_load_vector_seconds']=time.perf_counter()-started;save()
        progress(phase='candidate_basis_polynomial');started=time.perf_counter()
        phi=mass_orthogonal_basis(b,vectors);del vectors;model=polynomial(b,phi)
        result['basis_and_polynomial_seconds']=time.perf_counter()-started;save()
        np.savez_compressed(model_path,shapes=phi,**model)
        write(metadata,{'signature':signature,'model_sha256':file_sha(model_path),'rank':phi.shape[1],
            'dynamic_load_vector_seconds':result['dynamic_load_vector_seconds'],'basis_and_polynomial_seconds':result['basis_and_polynomial_seconds'],
            'basis_from_static_snapshots_and_predeclared_linear_operator_shifts':True,'basis_fitted_to_heldout_dynamic_trajectory':False})
    rank=phi.shape[1];result.update(state='static_validation',rank=rank,model_sha256=file_sha(model_path));save()
    print(json.dumps({'stage':'P2_candidate_built','rank':rank}),flush=True)
    static=[]
    if (previous.get('implementation_sha256')==digest and previous.get('model_sha256')==result['model_sha256']
            and [r['pressure_mmhg'] for r in previous.get('static_checks',[])]==list(a.static_pressures)):
        static=previous['static_checks'];result['static_checks']=static;save()
    for pressure in tuple(a.static_pressures)[len(static):]:
        progress(phase='candidate_static',pressure_mmhg=pressure);solve_start=time.perf_counter()
        initial=training[-1]*(pressure/10);full,metrics=full_static(reference,pressure*MMHG_TO_PA,initial)
        q0=phi.T@b.mass_action(initial).ravel();q=static_coordinates(model,pressure/10,q0);field=(phi@q).reshape(-1,3)
        error=relative_change(b,full,field);_,g,j=b.evaluate(field,pressure*MMHG_TO_PA)
        residual=float(np.linalg.norm(g.ravel()[reference.free])/np.linalg.norm(b.external.ravel()[reference.free]))
        static.append({'pressure_mmhg':pressure,'relative_volume_L2':error,'full_force_residual':residual,'minimum_quadrature_jacobian':float(j.min()),
            'passed':bool(error<=.01 and residual<=.01 and j.min()>0),'wall_seconds':time.perf_counter()-solve_start,'full_FEM':metrics})
        result['static_checks']=static;save()
        print(json.dumps({'stage':'P2_candidate_static','pressure_mmhg':pressure,'error':error,'residual':residual}),flush=True)
    if not all(r['passed'] for r in static) and strict(tag):
        result.update(state='static_validation_failed');save();reference.close();return result
    result['state']='dynamic_validation';save();q=np.zeros(rank);velocity=q.copy();dt=reference.dt
    mass_phi=np.column_stack([b.mass_action(phi[:,i].reshape(-1,3)).ravel() for i in range(rank)])
    sums=np.zeros(6);per_cycle=[];records=[];steps=[];begin=1;checkpoint=folder/'P2_candidate_dynamic_checkpoint.npz'
    minimum=1.;maximum_loaded=0.;cycle_error=cycle_reference=0.
    if checkpoint.exists():
        with np.load(checkpoint) as data:
            if str(data['signature'])==dynamic_signature:
                q=data['q'];velocity=data['velocity'];reference.u=data['u'];reference.v=data['v'];sums=data['sums'];begin=int(data['index'])+1
                per_cycle=json.loads(str(data['cycles']));records=json.loads(str(data['records']))
                minimum,maximum_loaded,cycle_error,cycle_reference=data['extra']
                if 'steps' in data.files:steps=[list(r) for r in data['steps']]
    first_cycle=None
    if begin<=240 and trace_ok:
        first_cycle=np.load(trace,mmap_mode='r')
        if first_cycle.shape!=(240,len(reference.free)):first_cycle=None
    result['first_cycle_full_FEM_source']=str(trace.relative_to(NEW)) if first_cycle is not None else 'recomputed';save()
    started=time.perf_counter();cycle_start=started;last=a.end_step or cycles*240
    for index in range(begin,last+1):
        progress(phase='candidate_dynamic',step=index)
        cycle=(index-1)//240;amplitude=(10.,10.,3.5,8.75,5.)[cycle%5]
        scale=amplitude/10*pressure_protocol((index%240)*dt,'filtered_release');pressure=10*MMHG_TO_PA*scale
        if first_cycle is not None and index<=240:
            reference.u=np.array(first_cycle[index-1])
            reference.v=(reference.u-(np.array(first_cycle[index-2]) if index>1 else 0.))/dt
            metrics={'reused_from_time_convergence_trace':True,'minimum_quadrature_jacobian':temporal['minimum_quadrature_jacobian_by_rate']['240']}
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
        steps.append([index,err,ref,residual,external,force_scale])
        if index%24==0:records.append({'step':index,'reference':metrics,'ROM_force_relative':residual/max(force_scale,1e-8)})
        if index%240==0:
            per_cycle.append({'cycle':cycle+1,'amplitude_mmhg':amplitude,'relative_volume_trajectory_L2':float(np.sqrt(cycle_error/max(cycle_reference,1e-30))),
                'wall_seconds_this_segment':time.perf_counter()-cycle_start})
            cycle_error=cycle_reference=0.;cycle_start=time.perf_counter()
            result.update(completed_cycles=cycle+1,cycles=per_cycle,relative_volume_trajectory_L2=float(np.sqrt(sums[0]/max(sums[1],1e-30))),
                minimum_quadrature_jacobian=minimum);save()
            print(json.dumps({'stage':'P2_candidate_dynamic','cycle':cycle+1,'error':per_cycle[-1]['relative_volume_trajectory_L2']}),flush=True)
        if index%24==0 or index==last:
            temporary=checkpoint.with_name(checkpoint.stem+'_temporary.npz')
            np.savez_compressed(temporary,signature=dynamic_signature,index=index,q=q,velocity=velocity,u=reference.u,v=reference.v,sums=sums,
                extra=np.array([minimum,maximum_loaded,cycle_error,cycle_reference]),cycles=json.dumps(per_cycle),records=json.dumps(records),
                steps=np.array(steps))
            temporary.replace(checkpoint)
            result.update(completed_steps=index);save()
            print(json.dumps({'stage':'P2_candidate_dynamic_step','completed_steps':index,'wall_seconds':time.perf_counter()-started}),flush=True)
    np.savez_compressed(folder/'P2_candidate_steps.npz',steps=np.array(steps),
        columns=np.array(['step','error_mass_norm2','reference_mass_norm2','force_residual_N','external_force_N','force_scale_N']))
    if a.end_step:
        reference.close();result.update(state='partial',end_step=a.end_step,completed_steps=last,end_utc=utc(),
            dynamic_wall_seconds_current_segment=time.perf_counter()-started);save();return result
    error=float(np.sqrt(sums[0]/max(sums[1],1e-30)));peak=float(np.sqrt(sums[2]/max(sums[3],1e-30)));force=float(np.sqrt(sums[4]/max(sums[5],1e-30)))
    passed=bool(error<=.01 and peak<=.01 and force<=.01 and maximum_loaded<=.01 and minimum>0 and all(r['relative_volume_trajectory_L2']<=.01 for r in per_cycle))
    if pipeline_digest()!=digest:raise RuntimeError('Pipeline implementation changed during candidate validation')
    result.update(state='complete',passed=passed,relative_volume_trajectory_L2=error,peak_volume_error_ratio=peak,
        force_trajectory_relative_L2=force,maximum_loaded_force_residual=maximum_loaded,minimum_quadrature_jacobian=minimum,
        all_time_steps_compared_to_full_FEM=True,steps=cycles*240,cycles=per_cycle,dynamic_wall_seconds_current_segment=time.perf_counter()-started,
        ready_for_runtime_integration=passed,runtime_promoted=False,end_utc=utc());save();reference.close();return result


FUNCTIONS={'p1':stage_p1,'spatial':stage_spatial,'time':stage_time,'candidate':stage_candidate}


def worker(a):
    folder=PIPELINE/a.tag;status_path=folder/f'{a.worker}_worker_status.json';status={'token':a.token,'pid':os.getpid(),'phase':'waiting_for_supervisor'}
    def progress(**record):
        status.clear();status.update(token=a.token,pid=os.getpid(),utc=utc(),**record);write(status_path,status)
    progress(phase='waiting_for_supervisor');deadline=time.monotonic()+60
    while not (folder/f'{a.worker}_permit_{a.token}').exists():
        if time.monotonic()>deadline:raise TimeoutError('Supervisor permission was not issued')
        time.sleep(.05)
    try:
        result=FUNCTIONS[a.worker](a.tag,folder,a,progress)
        progress(phase='finished',state=result.get('state'),passed=result.get('passed'))
        if strict(a.tag):ok=result.get('state')=='complete' and result.get('passed') is True
        else:ok=result.get('state') in NONSTRICT_STATES
        return 0 if ok else 2
    except BaseException as exc:
        record=read(folder/RECORDS[a.worker]);record.update(state='failed',passed=False,error=str(exc),error_type=type(exc).__name__,
            resource_exhaustion=isinstance(exc,MemoryError),traceback=traceback.format_exc(),end_utc=utc())
        write(folder/RECORDS[a.worker],record);progress(phase='failed',error=str(exc));raise


# ---------------------------------------------------------------- supervisor side

def resources(available_gib,gpu_idle_mib):
    """Other P2 numerical processes (this supervisor and its launcher excluded), available memory, GPU memory."""
    from .p2_patient_probe import gpu_memory_mib
    mine={os.getpid(),os.getppid()}
    script=("Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | Where-Object { $_.CommandLine -match 'src\\.p2_|p2_candidate' -and "
        "$_.CommandLine -notmatch 'p2_gate' } | ForEach-Object { $_.ProcessId };'mem';(Get-CimInstance Win32_PerfFormattedData_PerfOS_Memory).AvailableMBytes")
    out=subprocess.run(['powershell','-NoProfile','-Command',script],capture_output=True,text=True,timeout=120,
        creationflags=subprocess.CREATE_NO_WINDOW).stdout.split()
    split=out.index('mem');others=[int(p) for p in out[:split] if int(p) not in mine]
    info={'other_p2_python_pids':others,'available_GiB':int(out[split+1])/1024,'gpu_used_MiB':gpu_memory_mib()};problems=[]
    if others:problems.append(f'{len(others)} other p2 python process(es) alive')
    if info['available_GiB']<available_gib:problems.append(f"available memory {info['available_GiB']:.1f} GiB < {available_gib}")
    if info['gpu_used_MiB'] is None:problems.append('GPU memory could not be read')
    elif info['gpu_used_MiB']>gpu_idle_mib:problems.append(f"GPU memory {info['gpu_used_MiB']:.0f} MiB > {gpu_idle_mib}")
    return problems,info


def verify(stage,folder,tag,digest):
    """Result completeness and signatures of a finished stage; returns the list of problems."""
    import numpy as np
    record=read(folder/RECORDS[stage]);problems=[]
    if record.get('implementation_sha256')!=digest:problems.append('implementation digest differs')
    if strict(tag) and (record.get('state')!='complete' or record.get('passed') is not True):
        problems.append(f"state {record.get('state')}, passed {record.get('passed')}")
    if not strict(tag) and record.get('state') not in NONSTRICT_STATES:problems.append(f"state {record.get('state')}")
    if stage=='p1' and (not (folder/'P1_level0.npz').exists() or file_sha(folder/'P1_level0.npz')!=record.get('P1_sha256')):
        problems.append('P1_level0.npz missing or modified')
    if stage=='spatial':
        for name,sha in record.get('artifact_sha256',{}).items():
            if not (folder/name).exists() or file_sha(folder/name)!=sha:problems.append(f'{name} missing or modified')
    if stage=='time':
        for name,sha in record.get('trace_sha256',{}).items():
            path=folder/name
            if not path.exists() or file_sha(path)!=sha:problems.append(f'{name} missing or modified');continue
            rows=np.load(path,mmap_mode='r')
            if rows.shape[0]!=240 or not np.isfinite(np.asarray(rows[-1])).all():problems.append(f'{name} incomplete')
        if len(record.get('trace_sha256',{}))!=(1 if record.get('state')=='partial' else len(RATES)):problems.append('trace signatures missing')
    if stage=='candidate' and (not (folder/'P2_reduced_candidate.npz').exists() or file_sha(folder/'P2_reduced_candidate.npz')!=record.get('model_sha256')):
        problems.append('P2_reduced_candidate.npz missing or modified')
    return problems


def run_stage(stage,a,folder,chain,save_chain):
    from .bounded_process import OwnedJob,memory_sample,GIB
    from .p2_patient_probe import gpu_memory_mib
    token=f'{stage}_'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'_'+uuid.uuid4().hex[:6]
    report={'stage':stage,'token':token,'start_utc':utc(),'state':'starting','budgets':{'private_GiB':a.private_gb,'reserve_GiB':a.reserve_gb,
        'stale_hours':a.stale_hours}};chain['stages'][stage]=report;save_chain()
    status_path=folder/f'{stage}_worker_status.json';log_path=folder/f'{stage}_output.log';memory_log=folder/f'{stage}_memory.jsonl'
    job=OwnedJob(int(a.private_gb*GIB));process=None;worker_pid=None;begin=time.monotonic();last_gpu=last_log=0.
    try:
        with log_path.open('a',encoding='utf-8') as log:
            command=[sys.executable,'-u','-m','src.p2_patient_pipeline','--worker',stage,'--token',token,'--tag',a.tag,
                '--max-level',str(a.max_level),'--memory-budget-gb',repr(a.memory_budget_gb),'--cycles',str(a.cycles),
                '--end-step',str(a.end_step),'--static-pressures',*map(repr,a.static_pressures)]+(['--reference-case',a.reference_case] if a.reference_case else [])
            threads={'OPENBLAS_NUM_THREADS':str(a.threads),'OMP_NUM_THREADS':str(a.threads),'MKL_NUM_THREADS':str(a.threads)} if a.threads else {}
            report['thread_environment']=threads or 'library default'
            process=subprocess.Popen(command,cwd=CODE,stdout=log,stderr=subprocess.STDOUT,creationflags=subprocess.CREATE_NO_WINDOW,
                env=dict(os.environ,PYTHONIOENCODING='utf-8',**threads))
            job.add(process.pid);report['launcher_pid']=process.pid
            while process.poll() is None:
                status=read(status_path)
                if status.get('token')==token:
                    if worker_pid is None:
                        worker_pid=int(status['pid']);job.add(worker_pid);report['worker_pid']=worker_pid
                        (folder/f'{stage}_permit_{token}').write_text(token,encoding='ascii')
                    report['phase']={k:v for k,v in status.items() if k not in ('token','pid')}
                sample=memory_sample(worker_pid or process.pid)
                if sample:
                    for key in ('working_bytes','private_bytes','peak_commit_bytes'):report['maximum_'+key]=max(report.get('maximum_'+key,0),sample[key])
                    report['minimum_system_available_bytes']=min(report.get('minimum_system_available_bytes',sample['system_available_bytes']),
                        sample['system_available_bytes'])
                    if time.monotonic()-last_gpu>=30:
                        last_gpu=time.monotonic();gpu=gpu_memory_mib()
                        if gpu is not None:report['maximum_gpu_used_MiB']=max(report.get('maximum_gpu_used_MiB',0),gpu)
                    if time.monotonic()-last_log>=10:
                        last_log=time.monotonic()
                        with memory_log.open('a',encoding='utf-8') as memory:
                            memory.write(json.dumps(dict(sample,phase=report.get('phase',{}).get('phase'),elapsed=time.monotonic()-begin))+'\n')
                    reason=None
                    if sample['private_bytes']>a.private_gb*GIB:reason='private_memory_budget'
                    elif sample['system_available_bytes']<a.reserve_gb*GIB:reason='system_memory_reserve'
                else:reason=None
                touched=max([p.stat().st_mtime for p in (status_path,log_path) if p.exists()] or [time.time()])
                if time.time()-touched>a.stale_hours*3600:reason='no_progress_for_stale_hours'
                if worker_pid is None and time.monotonic()-begin>120:reason='worker_did_not_report'
                if reason:
                    report.update(state='budget_exceeded',reason=reason);save_chain();job.stop();process.wait(timeout=30);break
                report.update(state='running',elapsed_seconds=time.monotonic()-begin);save_chain();time.sleep(1)
        report['exit_code']=process.wait()
        if report['state']!='budget_exceeded':report['state']='exited'
    except BaseException as exc:
        report.update(state='supervisor_failed',error=str(exc))
        try:job.stop()
        except OSError:pass
    finally:
        job.close();report.update(end_utc=utc(),elapsed_seconds=time.monotonic()-begin);save_chain()
    return report


def supervise(a):
    from .campaign_lock import exclusive_campaign
    folder=PIPELINE/a.tag;folder.mkdir(parents=True,exist_ok=True);chain_path=folder/'chain.json'
    chain={'tag':a.tag,'start_utc':utc(),'stages':{},'arguments':vars(a)}
    def save_chain():write(chain_path,chain)
    def stop(reason):
        chain.update(state='stopped',stop_reason=reason,end_utc=utc());save_chain()
        print(json.dumps({'tag':a.tag,'state':'stopped','reason':reason}),flush=True);return 1
    save_chain()
    with exclusive_campaign(LOCK):
        digest=pipeline_digest();chain['implementation_sha256']=digest
        for stage in STAGES[STAGES.index(a.start):STAGES.index(a.stop)+1]:
            deadline=time.monotonic()+a.wait_resources_seconds
            while True:
                problems,info=resources(a.available_gib,a.gpu_idle_mib)
                if not problems or time.monotonic()>deadline:break
                time.sleep(30)
            chain.setdefault('resource_checks',{})[stage]={'problems':problems,**info};save_chain()
            if problems:return stop(f'{stage}: resources not free: '+'; '.join(problems))
            report=run_stage(stage,a,folder,chain,save_chain)
            if report['state']!='exited' or report.get('exit_code')!=0:
                record=read(folder/RECORDS[stage])
                return stop(f"{stage}: {report['state']} {report.get('reason','')} exit {report.get('exit_code')} record state {record.get('state')} "
                    f"passed {record.get('passed')} error {record.get('error','')}".strip())
            problems=verify(stage,folder,a.tag,digest);report['verification_problems']=problems;save_chain()
            if problems:return stop(f'{stage}: verification failed: '+'; '.join(problems))
            print(json.dumps({'tag':a.tag,'stage':stage,'state':'verified','elapsed_seconds':report['elapsed_seconds']}),flush=True)
    chain.update(state='complete',end_utc=utc());save_chain();return 0


def main():
    p=argparse.ArgumentParser();p.add_argument('--tag',required=True);p.add_argument('--worker',choices=STAGES);p.add_argument('--token')
    p.add_argument('--start',choices=STAGES,default='p1');p.add_argument('--stop',choices=STAGES,default='candidate')
    p.add_argument('--max-level',type=int,default=2);p.add_argument('--memory-budget-gb',type=float,default=8.)
    p.add_argument('--cycles',type=int,default=5);p.add_argument('--private-gb',type=float,default=12.)
    p.add_argument('--reserve-gb',type=float,default=.5);p.add_argument('--stale-hours',type=float,default=3.)
    p.add_argument('--available-gib',type=float,default=4.);p.add_argument('--gpu-idle-mib',type=float,default=2600.)
    p.add_argument('--wait-resources-seconds',type=float,default=600.)
    p.add_argument('--reference-case',help='check runs only: read this signed case (e.g. patient52) read-only as the level/time source')
    p.add_argument('--end-step',type=int,default=0,help='check runs only: stop the time/candidate stage after this 240-Hz step')
    p.add_argument('--static-pressures',type=float,nargs='+',default=[3.5,8.75])
    p.add_argument('--threads',type=int,default=0,help='BLAS/OpenMP threads of the worker; 0 keeps the library default')
    a=p.parse_args()
    if a.cycles<5:p.error('At least five continuous cycles are required')
    if strict(a.tag) and (a.reference_case or a.end_step or a.static_pressures!=[3.5,8.75]):
        p.error('--reference-case, --end-step and other static pressures are only for smoke/check tags')
    if a.worker:return worker(a)
    if STAGES.index(a.stop)<STAGES.index(a.start):p.error('--stop precedes --start')
    return supervise(a)


if __name__=='__main__':raise SystemExit(main())
