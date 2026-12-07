"""Parameterised P2 resource and short-segment probe for any patient geometry.

One code path for every patient: the P1 mesh comes from `build_xpbd_mesh`, is refined
`level` times, and is advanced with the streamed-GPU dynamic reference from the
analytic zero-load rest state through the loading ramp of `filtered_release`.
Each stage reports wall time, process memory and GPU memory under an OS job budget.
The final displacement is stored so that 240/480/960 Hz runs of the same segment can
be compared without reusing another patient's time-step result.
"""
import argparse,hashlib,json,os,subprocess,sys,time,traceback,uuid
from datetime import datetime,timezone
from pathlib import Path

CODE=Path(__file__).resolve().parents[1]
NEW=CODE.parent/'03_분석결과'/'11_convergence_rebuild'
PROBES=NEW/'patient_probes'
REST_UNTIL=.1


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


def gpu_memory_mib():
    try:
        out=subprocess.run(['nvidia-smi','--query-gpu=memory.used','--format=csv,noheader,nounits'],capture_output=True,text=True,timeout=5,
            creationflags=subprocess.CREATE_NO_WINDOW)
        return float(out.stdout.split()[0]) if out.returncode==0 else None
    except (OSError,ValueError,IndexError,subprocess.TimeoutExpired):return None


RUNNING_CANDIDATE_STATES={'building','static_validation','dynamic_validation'}


def candidate_active():
    """Reason string while a candidate validation is unfinished or its process is alive.

    The pid file holds the launcher, not the numerical process, so the process table is searched."""
    state=read(NEW/'patient52_P2_candidate_validation.json').get('state')
    query=("@(Get-CimInstance Win32_Process | Where-Object { $_.CommandLine -match 'p2_candidate_run' "
        "-and $_.CommandLine -notmatch 'Get-CimInstance' }).Count")
    try:
        out=subprocess.run(['powershell','-NoProfile','-Command',query],capture_output=True,text=True,timeout=60,
            creationflags=subprocess.CREATE_NO_WINDOW)
        alive=int(out.stdout.strip() or 0)
    except (OSError,ValueError,subprocess.TimeoutExpired):alive=None
    if alive is None:return 'process table could not be read'
    if alive:return f'{alive} candidate validation process(es) alive'
    if state in RUNNING_CANDIDATE_STATES:return f'candidate validation state is {state} without a live process; inspect before probing'
    return None


def segment(dt,end_time):
    start=round(REST_UNTIL/dt);end=round(end_time/dt)
    if abs(start*dt-REST_UNTIL)>1e-12 or abs(end*dt-end_time)>1e-12 or end<=start:
        raise ValueError('Rest time and end time must be whole multiples of dt')
    return start,end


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
    stages={};reference=accelerator=None
    def stage(name,function):
        emit({'phase':name});started=time.perf_counter();value=function()
        stages[name]={'seconds':time.perf_counter()-started};emit({'phase':name+'_done','stages':stages});return value
    try:
        import numpy as np,yaml
        from .project_paths import dataset_root
        from .vtk_loader import build_xpbd_mesh,MMHG_TO_PA
        from .fem_discretization import refine
        from .patient_reduced import pressure_protocol
        from . import p2_p_multigrid
        from .p2_streamed_gpu import attach,digest as streamed_digest
        start,end=segment(a.dt,a.end_time)
        root=dataset_root(CODE/'config.yaml',yaml.safe_load((CODE/'config.yaml').read_text(encoding='utf-8')))
        mesh=stage('P1_mesh',lambda:build_xpbd_mesh(root,a.patient))
        rest,tets,faces,fixed=mesh.rest_points_m,mesh.tets,mesh.pressure_triangles,mesh.fixed_mask
        p1={'nodes':len(rest),'elements':len(tets),'pressure_triangles':len(faces),'fixed_nodes':int(fixed.sum()),
            'minimum_rest_volume_m3':float(np.abs(mesh.tet_rest_volumes_m3).min()),'minimum_altitude_m':float(np.min(mesh.minimum_altitude_m))}
        def refined():
            r=(rest,tets,faces,fixed)
            for _ in range(a.level):r=refine(*r)[:4]
            return r
        args=stage('refinement',refined)
        geometry_sha=hashlib.sha256(b''.join(np.ascontiguousarray(x).tobytes() for x in args)).hexdigest()
        existing=NEW/f'patient{a.patient}_P2_level{a.level}.npz';matches=None
        if existing.exists():
            with np.load(existing) as data:
                matches=all(np.array_equal(data[k],x) for k,x in zip(('corner_rest','corner_tets','corner_faces','corner_fixed'),args))
        original=p2_p_multigrid.ChunkedQuadraticStVK
        p2_p_multigrid.ChunkedQuadraticStVK=lambda *x,**k:original(*x,young=a.young,poisson=a.poisson,**k)
        try:reference=stage('reference_initialization',lambda:p2_p_multigrid.dynamic_reference(*args,dt=a.dt,rate=a.damping_rate))
        finally:p2_p_multigrid.ChunkedQuadraticStVK=original
        accelerator=stage('streamed_GPU_initialization',lambda:attach(reference))
        b=reference.backend
        emit({'P1':p1,'P2':{'level':a.level,'nodes':len(b.rest),'corner_elements':len(args[1]),'quadrature_points':len(args[1])*14,
            'free_dofs':len(reference.free),'geometry_sha256':geometry_sha,'matches_existing_level_artifact':matches},
            'material':{'young_Pa':b.mu*2*(1+a.poisson),'poisson':a.poisson,'mu':b.mu,'lam':b.lam}})
        records=[];passed=True;digest=streamed_digest()
        for index in range(start+1,end+1):
            pressure=a.load_mmhg*MMHG_TO_PA*pressure_protocol(index*a.dt,'filtered_release')
            emit({'phase':'step','step':index,'time_s':index*a.dt,'pressure_mmhg':pressure/MMHG_TO_PA});started=time.perf_counter()
            metrics=reference.advance(pressure)
            ok=bool((metrics['relative_force_residual']<=1e-7 or metrics['absolute_force_residual_N']<=1e-12)
                and metrics['minimum_quadrature_jacobian']>0 and np.isfinite(reference.u).all() and np.isfinite(reference.v).all())
            records.append({'step':index,'time_s':index*a.dt,'step_seconds':time.perf_counter()-started,'passed':ok,'metrics':metrics})
            write(folder/'completed_steps.json',{'records':records});passed=passed and ok
            if not ok:break
        np.savez_compressed(folder/'final_state.npz',u=reference.u,v=reference.v,free=reference.free,time_s=records[-1]['time_s'],
            dt=a.dt,geometry_sha256=geometry_sha,streamed_digest=digest)
        seconds=[r['step_seconds'] for r in records]
        result={'passed':passed and digest==streamed_digest() and len(records)==end-start,'stages':stages,'P1':p1,
            'P2':status.get('P2'),'material':status.get('material'),'records':records,
            'step_seconds':{'first':seconds[0],'median':float(np.median(seconds)),'maximum':max(seconds)},
            'streamed_digest':digest,'final_state':'final_state.npz'}
        write(folder/'worker_result.json',result);emit({'phase':'finished','passed':result['passed']})
    except BaseException as exc:
        write(folder/'worker_result.json',{'passed':False,'error':str(exc),'error_type':type(exc).__name__,'stages':stages,
            'resource_exhaustion':isinstance(exc,MemoryError),'traceback':traceback.format_exc()})
        emit({'phase':'failed','error':str(exc)});raise
    finally:
        if accelerator:accelerator.close()
        if reference is not None and hasattr(reference,'close'):reference.close()


def supervise(a):
    from .bounded_process import OwnedJob,memory_sample,budget_reason,GIB
    from .campaign_lock import exclusive_campaign
    active=candidate_active()
    if active and not a.allow_concurrent:raise SystemExit('Probe refused: '+active)
    start,end=segment(a.dt,a.end_time)
    identifier=f'patient{a.patient:02d}_L{a.level}_dt{round(1/a.dt)}_'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'_'+uuid.uuid4().hex[:6]
    folder=PROBES/identifier;folder.mkdir(parents=True)
    report={'state':'starting','passed':False,'run_directory':str(folder),'patient_id':a.patient,'level':a.level,
        'dt_s':a.dt,'segment':{'from_time_s':start*a.dt,'to_time_s':end*a.dt,'steps':end-start,'protocol':'filtered_release',
        'initial_state':'analytic zero-load rest (pressure is zero until 0.1 s)'},
        'load_increment_mmhg':a.load_mmhg,'young_Pa':a.young,'poisson':a.poisson,'damping_rate_per_s_assumed':a.damping_rate,
        'budgets':{'setup_seconds':a.setup_seconds,'step_seconds':a.step_seconds,'private_GiB':a.private_gb,
            'working_GiB':a.working_gb,'reserve_GiB':a.reserve_gb},
        'probe_source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'start_utc':datetime.now(timezone.utc).isoformat(),
        'interpretation':'resource and short-segment measurement only; not a validation of accuracy'}
    def save():write(folder/'report.json',report)
    save();process=job=None;begin=time.monotonic();phase_begin=begin;phase=None;worker_pid=None;last_gpu=0.
    try:
        with exclusive_campaign(NEW.parent/'10_extended_verification'/'validation_workload.lock'):
            job=OwnedJob(int(a.private_gb*GIB))
            with (folder/'worker_output.log').open('a',encoding='utf-8') as log:
                command=[sys.executable,'-u','-m','src.p2_patient_probe','--worker',str(folder),'--token',identifier,
                    '--patient',str(a.patient),'--level',str(a.level),'--dt',repr(a.dt),'--end-time',repr(a.end_time),
                    '--load-mmhg',repr(a.load_mmhg),'--young',repr(a.young),'--poisson',repr(a.poisson),'--damping-rate',repr(a.damping_rate)]
                process=subprocess.Popen(command,cwd=CODE,stdout=log,stderr=subprocess.STDOUT,creationflags=subprocess.CREATE_NO_WINDOW,
                    env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',PYTHONIOENCODING='utf-8'))
                job.add(process.pid);report['launcher_pid']=process.pid;save()
                while process.poll() is None:
                    status=read(folder/'worker_status.json')
                    if status:
                        if status.get('token')!=identifier:raise RuntimeError('Worker ownership token mismatch')
                        if worker_pid is None:
                            worker_pid=int(status['pid']);job.add(worker_pid);report['worker_pid']=worker_pid
                            (folder/'permit').write_text(identifier,encoding='ascii')
                        if (status.get('phase'),status.get('step'))!=phase:phase=(status.get('phase'),status.get('step'));phase_begin=time.monotonic()
                        report['phase']=status.get('phase');report['step']=status.get('step')
                    sample=memory_sample(worker_pid or process.pid)
                    if sample:
                        name=status.get('phase') or 'starting';peak=report.setdefault('stage_peaks',{}).setdefault(name,{})
                        for key in ('working_bytes','private_bytes','peak_commit_bytes'):
                            peak[key]=max(peak.get(key,0),sample[key]);report['maximum_'+key]=max(report.get('maximum_'+key,0),sample[key])
                        report['minimum_system_available_bytes']=min(report.get('minimum_system_available_bytes',sample['system_available_bytes']),sample['system_available_bytes'])
                        if time.monotonic()-last_gpu>=2:
                            last_gpu=time.monotonic();gpu=gpu_memory_mib()
                            if gpu is not None:peak['gpu_used_MiB']=max(peak.get('gpu_used_MiB',0),gpu);report['maximum_gpu_used_MiB']=max(report.get('maximum_gpu_used_MiB',0),gpu)
                        with (folder/'memory.jsonl').open('a',encoding='utf-8') as memory:
                            memory.write(json.dumps(dict(sample,phase=status.get('phase'),elapsed=time.monotonic()-begin))+'\n')
                    limit=a.step_seconds if status.get('phase')=='step' else a.setup_seconds
                    reason=budget_reason(sample,time.monotonic()-phase_begin,limit,int(a.private_gb*GIB),int(a.working_gb*GIB),int(a.reserve_gb*GIB))
                    if reason:
                        report.update(state='budget_exceeded',reason=reason,stopped_in_phase=status.get('phase'));save()
                        job.stop();process.wait(timeout=10);break
                    report.update(state='running',elapsed_seconds=time.monotonic()-begin);save();time.sleep(.5)
                result=read(folder/'worker_result.json');report.update(exit_code=process.wait(),worker_result=result)
                if report['state']!='budget_exceeded':
                    passed=process.returncode==0 and result.get('passed') is True
                    report.update(state='passed' if passed else 'failed',passed=passed)
                    if result.get('resource_exhaustion'):report.update(state='budget_exceeded',reason='memory_allocation_or_job_commit_limit')
    except BaseException as exc:
        report.update(state='supervisor_failed',error=str(exc),passed=False)
        if job:job.stop()
    finally:
        if job:job.close()
        report.update(end_utc=datetime.now(timezone.utc).isoformat(),elapsed_seconds=time.monotonic()-begin);save()
        write(PROBES/f'patient{a.patient:02d}_latest.json',report)
    print(json.dumps({k:report.get(k) for k in ('state','reason','passed','run_directory','elapsed_seconds',
        'maximum_private_bytes','maximum_gpu_used_MiB')}),flush=True)
    return 0 if report['passed'] else 1


def compare_time_levels(folders):
    """Relative mass-free Euclidean difference of the final free-DOF displacement between dt levels."""
    import numpy as np
    states=[]
    for folder in folders:
        with np.load(Path(folder)/'final_state.npz') as data:states.append({k:data[k] for k in data.files})
    if len({str(s['geometry_sha256']) for s in states})!=1 or len({float(s['time_s']) for s in states})!=1:
        raise RuntimeError('Time levels must share geometry and end time')
    states.sort(key=lambda s:-float(s['dt']));finest=states[-1]['u']
    rows=[{'dt_s':float(s['dt']),'relative_difference_to_finest':float(np.linalg.norm(s['u']-finest)/np.linalg.norm(finest))} for s in states]
    if len(rows)==3:
        coarse,middle=(np.linalg.norm(states[0]['u']-states[1]['u']),np.linalg.norm(states[1]['u']-finest))
        rows.append({'observed_order_from_three_levels':float(np.log(coarse/middle)/np.log(2)) if middle>0 else None,
            'note':'Euclidean nodal norm; constant dt ratio 2 assumed'})
    return rows


def main():
    p=argparse.ArgumentParser();p.add_argument('--worker',type=Path);p.add_argument('--token')
    p.add_argument('--patient',type=int,default=52);p.add_argument('--level',type=int,default=1)
    p.add_argument('--dt',type=float,default=1/240);p.add_argument('--end-time',type=float,default=.125)
    p.add_argument('--load-mmhg',type=float,default=10.);p.add_argument('--young',type=float,default=206000.)
    p.add_argument('--poisson',type=float,default=.45);p.add_argument('--damping-rate',type=float,default=5.)
    p.add_argument('--setup-seconds',type=float,default=1800);p.add_argument('--step-seconds',type=float,default=900)
    p.add_argument('--private-gb',type=float,default=12);p.add_argument('--working-gb',type=float,default=10)
    p.add_argument('--reserve-gb',type=float,default=1);p.add_argument('--allow-concurrent',action='store_true')
    p.add_argument('--compare',type=Path,nargs='+',help='Probe folders of one segment at different dt')
    a=p.parse_args()
    if a.compare:print(json.dumps(compare_time_levels(a.compare),indent=2));return 0
    if a.worker:worker(a.worker,a.token,a);return 0
    if not 0<=a.level<=2:p.error('Level must be 0, 1 or 2')
    if min(a.setup_seconds,a.step_seconds,a.private_gb,a.working_gb,a.reserve_gb,a.dt,a.load_mmhg)<=0:p.error('Budgets, dt and load must be positive')
    return supervise(a)


if __name__=='__main__':raise SystemExit(main())
