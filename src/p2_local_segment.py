"""Local time-step sensitivity test around a pressure transition (supplementary test).

Each run starts from a constructed state at t0 instead of the accumulated history:
  static_quasistatic_velocity  u0 = static equilibrium at p(t0), v0 = (u(p(t0+d)) - u0)/d
  static_zero_velocity         u0 = static equilibrium at p(t0), v0 = 0
and advances the full nonlinear FEM to t1 at the requested rate, storing the state at every
common 240-Hz step. Start, end and pressure instants are integer step numbers (time = index/hz),
so all rates evaluate identical instants; decimal times are for display only. Identical construction at every dt isolates local time-step sensitivity.
This is NOT time convergence of the full pressure protocol: the constructed state differs
from the accumulated one and the approximate velocity can excite artificial transients.
Initial-state sensitivity compares the two constructions; for patient 52 the stored
240/480/960-Hz histories of the full protocol give the accumulated-history reference.
"""
import argparse,hashlib,json,os,subprocess,sys,time,traceback,uuid
from datetime import datetime,timezone
from pathlib import Path
from .p2_patient_probe import CODE,NEW,PROBES,write,read,gpu_memory_mib,candidate_active

COMMON_HZ=240
MODES=('static_quasistatic_velocity','static_zero_velocity')


def grid(hz,start240,end240):
    """Step indices at `hz` for common 240-Hz step numbers; every time is index/hz, so equal instants are equal floats."""
    if hz%COMMON_HZ or end240<=start240:raise ValueError('hz must be a multiple of 240 and end after start')
    ratio=hz//COMMON_HZ;return start240*ratio,end240*ratio


def at(index,hz):return index/hz


def worker(folder,token,a):
    status={'token':token,'pid':os.getpid(),'phase':'waiting_for_supervisor'}
    def emit(record):
        status.update(record,utc=datetime.now(timezone.utc).isoformat());write(folder/'worker_status.json',status)
        with (folder/'events.jsonl').open('a',encoding='utf-8') as log:log.write(json.dumps(status)+'\n')
    emit({})
    deadline=time.monotonic()+30
    while not (folder/'permit').exists():
        if time.monotonic()>deadline:raise TimeoutError('Supervisor permission was not issued')
        time.sleep(.05)
    reference=accelerator=None
    try:
        import numpy as np,yaml
        from .project_paths import dataset_root
        from .vtk_loader import build_xpbd_mesh,MMHG_TO_PA
        from .fem_discretization import refine
        from .patient_reduced import pressure_protocol
        from .p2_p_multigrid import dynamic_reference
        from .p2_streamed_gpu import attach,digest as streamed_digest
        from .p2_candidate_run import full_static
        start,end=grid(a.hz,a.start_step240,a.end_step240);dt=1/a.hz;t0=at(a.start_step240,COMMON_HZ)
        velocity_ratio=a.velocity_hz//COMMON_HZ;t_velocity=at(a.start_step240*velocity_ratio+1,a.velocity_hz);velocity_delta=1/a.velocity_hz
        pressure=lambda t:a.load_mmhg*MMHG_TO_PA*pressure_protocol(t,'filtered_release')
        root=dataset_root(CODE/'config.yaml',yaml.safe_load((CODE/'config.yaml').read_text(encoding='utf-8')))
        mesh=build_xpbd_mesh(root,a.patient);args=(mesh.rest_points_m,mesh.tets,mesh.pressure_triangles,mesh.fixed_mask)
        for _ in range(a.level):args=refine(*args)[:4]
        geometry_sha=hashlib.sha256(b''.join(np.ascontiguousarray(x).tobytes() for x in args)).hexdigest()
        emit({'phase':'reference_initialization'});reference=dynamic_reference(*args,dt=dt);accelerator=attach(reference);digest=streamed_digest()
        emit({'phase':'initial_state'});started=time.perf_counter()
        half,half_metrics=full_static(reference,pressure(t0)/2,None)
        u0,metrics0=full_static(reference,pressure(t0),half)
        construction={'static_continuation':[{'pressure_mmhg':pressure(t0)/2/MMHG_TO_PA,**half_metrics},{'pressure_mmhg':pressure(t0)/MMHG_TO_PA,**metrics0}]}
        if a.mode=='static_quasistatic_velocity':
            u1,metrics1=full_static(reference,pressure(t_velocity),u0)
            velocity=(u1-u0)/velocity_delta
            construction['velocity']={'finite_difference_step':f'{a.start_step240*velocity_ratio+1}/{a.velocity_hz} s','time_s':t_velocity,
                'pressure_mmhg':pressure(t_velocity)/MMHG_TO_PA,**metrics1}
        else:velocity=np.zeros_like(u0)
        reference.u=u0.ravel()[reference.free].copy();reference.v=velocity.ravel()[reference.free].copy()
        construction.update(seconds=time.perf_counter()-started,initial_velocity_norm=float(np.linalg.norm(reference.v)),
            initial_displacement_norm=float(np.linalg.norm(reference.u)))
        emit({'phase':'steps','construction':construction})
        steps240=[a.start_step240];states=[reference.u.copy()];records=[];passed=True;ratio=a.hz//COMMON_HZ
        for index in range(start+1,end+1):
            clock=time.perf_counter();t=at(index,a.hz);metrics=reference.advance(pressure(t))
            ok=bool((metrics['relative_force_residual']<=1e-7 or metrics['absolute_force_residual_N']<=1e-12)
                and metrics['minimum_quadrature_jacobian']>0 and np.isfinite(reference.u).all())
            records.append({'step':index,'hz':a.hz,'time_s':t,'step_seconds':time.perf_counter()-clock,'passed':ok,'metrics':metrics})
            write(folder/'completed_steps.json',{'records':records});emit({'phase':'steps','step':index})
            if index%ratio==0:steps240.append(index//ratio);states.append(reference.u.copy())
            passed=passed and ok
            if not ok:break
        np.savez_compressed(folder/'common_time_states.npz',steps240=np.asarray(steps240),times=np.asarray(steps240)/COMMON_HZ,
            u=np.asarray(states),free=reference.free,hz=a.hz,geometry_sha256=geometry_sha,mode=a.mode,streamed_digest=digest,
            patient=a.patient,level=a.level)
        result={'passed':passed and digest==streamed_digest() and len(records)==end-start,'construction':construction,'records':records,
            'geometry_sha256':geometry_sha,'streamed_digest':digest,'states':'common_time_states.npz'}
        write(folder/'worker_result.json',result);emit({'phase':'finished','passed':result['passed']})
    except BaseException as exc:
        write(folder/'worker_result.json',{'passed':False,'error':str(exc),'error_type':type(exc).__name__,
            'resource_exhaustion':isinstance(exc,MemoryError),'traceback':traceback.format_exc()})
        emit({'phase':'failed','error':str(exc)});raise
    finally:
        if accelerator:accelerator.close()
        if reference is not None and hasattr(reference,'close'):reference.close()


def supervise(a):
    from .bounded_process import OwnedJob,memory_sample,budget_reason,GIB
    from .campaign_lock import exclusive_campaign
    active=candidate_active()
    if active:raise SystemExit('Local segment refused: '+active)
    start,end=grid(a.hz,a.start_step240,a.end_step240)
    identifier=f'local_patient{a.patient:02d}_{a.mode}_dt{a.hz}_'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'_'+uuid.uuid4().hex[:6]
    folder=PROBES/identifier;folder.mkdir(parents=True)
    report={'state':'starting','passed':False,'test':'local time-step sensitivity (supplementary; not full-protocol time convergence)',
        'patient_id':a.patient,'level':a.level,'hz':a.hz,'start_step240':a.start_step240,'end_step240':a.end_step240,
        'steps_at_hz':[start,end],'t0_s_display':round(a.start_step240/COMMON_HZ,4),'t1_s_display':round(a.end_step240/COMMON_HZ,4),
        'initial_state':a.mode,'load_increment_mmhg':a.load_mmhg,'velocity_hz':a.velocity_hz,
        'probe_source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'start_utc':datetime.now(timezone.utc).isoformat()}
    def save():write(folder/'report.json',report)
    save();process=job=None;begin=time.monotonic();phase_begin=begin;phase=None;worker_pid=None
    try:
        with exclusive_campaign(NEW.parent/'10_extended_verification'/'validation_workload.lock'):
            job=OwnedJob(int(a.private_gb*GIB))
            with (folder/'worker_output.log').open('a',encoding='utf-8') as log:
                command=[sys.executable,'-u','-m','src.p2_local_segment','--worker',str(folder),'--token',identifier,'--patient',str(a.patient),
                    '--level',str(a.level),'--hz',str(a.hz),'--start-step240',str(a.start_step240),'--end-step240',str(a.end_step240),
                    '--mode',a.mode,'--load-mmhg',repr(a.load_mmhg),'--velocity-hz',str(a.velocity_hz)]
                process=subprocess.Popen(command,cwd=CODE,stdout=log,stderr=subprocess.STDOUT,creationflags=subprocess.CREATE_NO_WINDOW,
                    env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',PYTHONIOENCODING='utf-8'))
                job.add(process.pid)
                while process.poll() is None:
                    status=read(folder/'worker_status.json')
                    if status:
                        if status.get('token')!=identifier:raise RuntimeError('Worker ownership token mismatch')
                        if worker_pid is None:
                            worker_pid=int(status['pid']);job.add(worker_pid);(folder/'permit').write_text(identifier,encoding='ascii')
                        if (status.get('phase'),status.get('step'))!=phase:phase=(status.get('phase'),status.get('step'));phase_begin=time.monotonic()
                    sample=memory_sample(worker_pid or process.pid)
                    if sample:report['maximum_private_bytes']=max(report.get('maximum_private_bytes',0),sample['private_bytes'])
                    gpu=gpu_memory_mib()
                    if gpu is not None:report['maximum_gpu_used_MiB']=max(report.get('maximum_gpu_used_MiB',0),gpu)
                    limit=a.step_seconds if status.get('phase')=='steps' else a.setup_seconds
                    reason=budget_reason(sample,time.monotonic()-phase_begin,limit,int(a.private_gb*GIB),int(a.working_gb*GIB),int(a.reserve_gb*GIB))
                    if reason:
                        report.update(state='budget_exceeded',reason=reason);save();job.stop();process.wait(timeout=10);break
                    report.update(state='running',phase=status.get('phase'),elapsed_seconds=time.monotonic()-begin);save();time.sleep(2)
                result=read(folder/'worker_result.json');report.update(exit_code=process.wait(),worker_result=result)
                if report['state']!='budget_exceeded':
                    report.update(state='passed' if process.returncode==0 and result.get('passed') is True else 'failed',
                        passed=process.returncode==0 and result.get('passed') is True)
    except BaseException as exc:
        report.update(state='supervisor_failed',error=str(exc),passed=False)
        if job:job.stop()
    finally:
        if job:job.close()
        report.update(end_utc=datetime.now(timezone.utc).isoformat(),elapsed_seconds=time.monotonic()-begin);save()
    print(json.dumps({k:report.get(k) for k in ('state','reason','passed','elapsed_seconds')}|{'folder':str(folder)}),flush=True)
    return 0 if report['passed'] else 1


def compare(folders,patient):
    """Both norms at matched 240-Hz step numbers (t0 excluded). The Euclidean free-DOF norm depends on
    the node distribution and is not comparable with the mass-norm errors reported elsewhere."""
    import numpy as np,yaml
    from .project_paths import dataset_root
    from .vtk_loader import build_xpbd_mesh
    from .fem_discretization import refine
    from .p2_fem import QuadraticStVK
    from .p2_dynamic import CachedConsistentMass
    runs=[]
    for folder in folders:
        with np.load(Path(folder)/'common_time_states.npz') as d:runs.append({k:d[k] for k in d.files})
    if len({str(r['geometry_sha256']) for r in runs})!=1 or len({int(r['level']) for r in runs})!=1:raise RuntimeError('Runs use different geometry')
    steps=runs[0]['steps240']
    if any(not np.array_equal(r['steps240'],steps) for r in runs):raise RuntimeError('Runs are not on identical 240-Hz step numbers')
    root=dataset_root(CODE/'config.yaml',yaml.safe_load((CODE/'config.yaml').read_text(encoding='utf-8')))
    mesh=build_xpbd_mesh(root,patient);args=(mesh.rest_points_m,mesh.tets,mesh.pressure_triangles,mesh.fixed_mask)
    for _ in range(int(runs[0]['level'])):args=refine(*args)[:4]
    if hashlib.sha256(b''.join(np.ascontiguousarray(x).tobytes() for x in args)).hexdigest()!=str(runs[0]['geometry_sha256']):
        raise RuntimeError('Rebuilt geometry differs from the runs')
    backend=QuadraticStVK(*args,defer_runtime_buffers=True);mass=CachedConsistentMass(backend);free=runs[0]['free']
    def m2(x):
        full=np.zeros_like(backend.rest);full.ravel()[free]=x;return float(np.sum(full*mass(full)))
    def rel(x,y):
        return {'euclidean_free_dof':float(np.linalg.norm(x-y)/max(np.linalg.norm(y),1e-300)),'mass':float(np.sqrt(m2(x-y)/max(m2(y),1e-300)))}
    def worst(pairs):
        values=[rel(x,y) for x,y in pairs];return {k:max(v[k] for v in values) for k in values[0]}
    out={'norms':'maximum over matched 240-Hz steps of relative differences; mass norm is the one comparable with the reported trajectory errors',
        'steps240':[int(s) for s in steps[1:]],'test':'local time-step sensitivity (supplementary)'}
    by=lambda mode:sorted([r for r in runs if str(r['mode'])==mode],key=lambda r:int(r['hz']))
    for mode in MODES:
        group=by(mode)
        if len(group)>=2:
            finest=group[-1]['u']
            out[mode]={'hz':[int(r['hz']) for r in group],'max_relative_difference_to_finest':[worst(zip(r['u'][1:],finest[1:])) for r in group]}
    pairs=[(q,z) for q in by(MODES[0]) for z in by(MODES[1]) if int(q['hz'])==int(z['hz'])]
    if pairs:out['initial_state_sensitivity']=[{'hz':int(q['hz']),'max_relative_difference':worst(zip(q['u'][1:],z['u'][1:]))} for q,z in pairs]
    if patient==52:
        rows=[int(s)-1 for s in steps[1:]];history={}
        for hz in (240,480,960):
            stored=np.load(NEW/f'patient52_P2_time_{hz}.npy',mmap_mode='r');history[hz]=[np.asarray(stored[r]) for r in rows]
        out['accumulated_history_rows']='row = 240-Hz step number - 1'
        out['accumulated_history_dt_sensitivity']={str(hz):worst(zip(history[hz],history[960])) for hz in (240,480)}
        out['constructed_vs_accumulated_history']=[{'mode':str(r['mode']),'hz':int(r['hz']),
            'max_relative_difference':worst(zip(r['u'][1:],history[int(r['hz'])]))} for r in runs if int(r['hz']) in history]
    return out


def main():
    p=argparse.ArgumentParser();p.add_argument('--worker',type=Path);p.add_argument('--token')
    p.add_argument('--patient',type=int,default=52);p.add_argument('--level',type=int,default=1)
    p.add_argument('--hz',type=int,default=240);p.add_argument('--start-step240',type=int,default=70);p.add_argument('--end-step240',type=int,default=77)
    p.add_argument('--mode',choices=MODES,default=MODES[0]);p.add_argument('--load-mmhg',type=float,default=10.)
    p.add_argument('--velocity-hz',type=int,default=960)
    p.add_argument('--setup-seconds',type=float,default=2400);p.add_argument('--step-seconds',type=float,default=900)
    p.add_argument('--private-gb',type=float,default=12);p.add_argument('--working-gb',type=float,default=10);p.add_argument('--reserve-gb',type=float,default=1)
    p.add_argument('--compare',type=Path,nargs='+')
    a=p.parse_args()
    if a.compare:print(json.dumps(compare(a.compare,a.patient),indent=2));return 0
    if a.worker:worker(a.worker,a.token,a);return 0
    return supervise(a)


if __name__=='__main__':raise SystemExit(main())
