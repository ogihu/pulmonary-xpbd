"""Isolated full-FEM online physics timing under the T29 protocol (patient 52, 240 Hz, filtered_release, one 1-s cycle).

The reference is built and stepped exactly as in the validated 240-Hz time reference; only the step call is timed.
Setup, checkpoints, the comparison with the stored 240-Hz trajectory and resource sampling are outside the timed region.
A run is credited only if it reproduces the stored trajectory and no competing numerical process or memory shortage was seen.

  python -m src.fem_online_timing --wait-for-chain patient9   # starts only after that chain completed and resources are free
  python -m src.fem_online_timing                             # starts now if resources are free

The module name avoids the supervisor's competing-run patterns, so the waiting process never blocks a running chain.
"""
import argparse,hashlib,json,os,platform,time
from datetime import datetime,timezone
from pathlib import Path
from .campaign_lock import exclusive_campaign
from .p2_patient_pipeline import LOCK,NEW,PIPELINE,resources,read,write
from .bounded_process import memory_sample,GIB
from .file_hash import sha256_file as sha

PATIENT,HZ,STEPS=52,240,240
RESULT=NEW/f'patient{PATIENT}_P2_fem_online_timing.json'
CHECKPOINT=NEW/f'patient{PATIENT}_P2_fem_online_timing_checkpoint.npz'
TOLERANCE=1e-6


def utc():return datetime.now(timezone.utc).isoformat()


def lock_free():
    try:
        with exclusive_campaign(LOCK):return True
    except RuntimeError:return False


def quantiles(seconds):
    import numpy as np
    v=np.asarray(seconds,dtype=float)
    if v.size==0:return None
    return {'median_s':float(np.median(v)),'p95_s':float(np.quantile(v,.95)),'p99_s':float(np.quantile(v,.99)),
        'max_s':float(v.max()),'min_s':float(v.min()),'mean_s':float(v.mean()),'samples':int(v.size)}


def wait_for_chain(tag,poll):
    path=PIPELINE/tag/'chain.json'
    while True:
        state=read(path).get('state')
        if state in ('complete','stopped') and lock_free():return state,read(path)
        time.sleep(poll)


def wait_for_resources(available_gib,gpu_idle_mib,seconds):
    deadline=time.monotonic()+seconds
    while True:
        problems,info=resources(available_gib,gpu_idle_mib)
        if not problems or time.monotonic()>deadline:return problems,info
        time.sleep(60)


def measure(a,before):
    import numpy as np
    from .p2_temporal_gate import make_reference,advance_pressure_only_reference,streamed_backend_digest
    from .patient_reduced import pressure_protocol
    from .vtk_loader import MMHG_TO_PA
    temporal=json.loads((NEW/f'patient{PATIENT}_P2_time_convergence.json').read_text(encoding='utf-8'))
    level=next(p for p in sorted(NEW.glob(f'patient{PATIENT}_P2_level*.npz')) if sha(p)==temporal['source_reference_sha256'])
    streamed=streamed_backend_digest()
    if streamed!=temporal['streamed_GPU_sha256']:raise SystemExit('Streamed GPU backend differs from the one that produced the stored 240-Hz trajectory')
    signature=hashlib.sha256((temporal['source_reference_sha256']+streamed+sha(Path(__file__))).encode()).hexdigest()
    result={'state':'running','patient_id':PATIENT,'rate_hz':HZ,'steps':STEPS,'protocol':'10-mmHg increment, filtered_release, one cycle, rest at t = 0',
        'signature':signature,'level_file':level.name,'level_sha256':temporal['source_reference_sha256'],'streamed_GPU_sha256':streamed,
        'timed_region':'advance_pressure_only_reference only (Newton solve of one implicit step); setup, checkpoint, comparison and sampling excluded',
        'environment':{'cpu':platform.processor(),'python':platform.python_version(),'threads_env':{k:os.environ.get(k) for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS')}},
        'resources_before':before,'start_utc':utc()}
    write(RESULT,result)
    with np.load(level) as data:args=tuple(data[k] for k in ('corner_rest','corner_tets','corner_faces','corner_fixed'))
    t=time.perf_counter();reference=make_reference(args,HZ,streamed);result['setup_seconds']=time.perf_counter()-t
    result['solver_backend']=getattr(reference,'solver_backend',None)
    result['damping_rate_s']=float(reference.rate) if getattr(reference,'rate',None) is not None else None
    stored=np.load(NEW/f'patient{PATIENT}_P2_time_{HZ}.npy',mmap_mode='r')
    wall=np.zeros(STEPS);internal=np.zeros(STEPS);newton=np.zeros(STEPS,int);matvecs=np.zeros(STEPS,int);rest=np.zeros(STEPS,bool)
    difference=np.zeros(STEPS);norm=np.zeros(STEPS);index=0;minimum=1.;checks=[];peak={'private':0,'available':None,'working_at_peak':0}
    sessions=[];history_missing=False
    if CHECKPOINT.exists():
        with np.load(CHECKPOINT) as data:
            if str(data['signature'])==signature:
                index=int(data['index']);reference.u=data['u'];reference.v=data['v'];minimum=float(data['minimum'])
                for name,array in (('wall',wall),('internal',internal),('newton',newton),('matvecs',matvecs),('rest',rest),('difference',difference),('norm',norm)):array[:]=data[name]
                if 'history' in data.files:
                    history=json.loads(str(data['history']));checks,peak,sessions=history['checks'],history['peak'],history['sessions']
                else:history_missing=True
    sessions.append({'start_utc':result['start_utc'],'first_step':index+1,'pid':os.getpid(),'resources_before':before})
    result.update(resumed_from_step=index,sessions=sessions,earlier_resource_history_missing=history_missing);done=index
    field=np.zeros_like(reference.full)
    def mass_norm2(values):
        field[:]=0;field.ravel()[reference.free]=values;return float(np.sum(field*reference.backend.mass_action(field,density=1.)))
    stop=None
    for step in range(index+1,STEPS+1):
        pressure=10*MMHG_TO_PA*pressure_protocol(step/HZ,'filtered_release')
        start=time.perf_counter();record=advance_pressure_only_reference(reference,pressure);wall[step-1]=time.perf_counter()-start
        internal[step-1]=record.get('wall_seconds',0.);newton[step-1]=record.get('newton_iterations',0);matvecs[step-1]=record.get('matvecs',0)
        rest[step-1]=bool(record.get('exact_unloaded_rest_solution',False));minimum=min(minimum,record['minimum_quadrature_jacobian'])
        target=np.asarray(stored[step-1]);difference[step-1]=mass_norm2(reference.u-target);norm[step-1]=mass_norm2(target);done=step
        sample=memory_sample(os.getpid())
        if sample:
            if sample['private_bytes']>peak['private']:peak.update(private=sample['private_bytes'],working_at_peak=sample['working_bytes'])
            peak['available']=min(peak['available'] or sample['system_available_bytes'],sample['system_available_bytes'])
            if sample['private_bytes']>a.private_gb*GIB:stop='private_memory_budget'
            elif sample['system_available_bytes']<a.reserve_gb*GIB:stop='system_memory_reserve'
        if step%24==0 or step==STEPS or stop:
            problems,info=resources(0,10**9);checks.append({'step':step,'utc':utc(),'other_p2_python_pids':info['other_p2_python_pids'],
                'available_GiB':info['available_GiB'],'gpu_used_MiB':info['gpu_used_MiB']})
            temporary=CHECKPOINT.with_name(CHECKPOINT.stem+'_temporary.npz')
            sessions[-1]['last_step']=step
            np.savez_compressed(temporary,signature=signature,index=step,u=reference.u,v=reference.v,minimum=minimum,wall=wall,internal=internal,
                newton=newton,matvecs=matvecs,rest=rest,difference=difference,norm=norm,
                history=json.dumps({'checks':checks,'peak':peak,'sessions':sessions}))
            temporary.replace(CHECKPOINT)
            result.update(completed_steps=step,resource_checks=checks);write(RESULT,result)
            print(json.dumps({'completed_steps':step,'last_step_s':wall[step-1],'other_p2':info['other_p2_python_pids']}),flush=True)
        if stop:break
    reference.close();loaded=~rest[:done]
    reproduction=float(np.sqrt(difference[:done].sum()/max(norm[:done].sum(),1e-300)))
    step_relative=np.sqrt(difference[:done]/np.maximum(norm[:done],1e-300))[loaded]
    contention=any(c['other_p2_python_pids'] for c in checks)
    low_memory=peak['available'] is not None and peak['available']<1*GIB
    complete=stop is None and done==STEPS
    result.update(state='complete' if complete else 'stopped',stop_reason=stop,completed_steps=done,end_utc=utc(),
        physics_per_step={'all_steps':quantiles(wall[:done]),'loaded_steps':quantiles(wall[:done][loaded]),
            'unloaded_rest_steps_solved_exactly':int(rest[:done].sum()),'total_seconds':float(wall[:done].sum()),
            'solver_reported_wall_seconds_total':float(internal[:done].sum()),
            'newton_iterations_loaded':{'median':float(np.median(newton[:done][loaded])),'max':int(newton[:done][loaded].max())} if loaded.any() else None,
            'matvecs_loaded':{'median':float(np.median(matvecs[:done][loaded])),'max':int(matvecs[:done][loaded].max())} if loaded.any() else None,
            'per_step_seconds_file':CHECKPOINT.name,
            'frame_comparison':'about 4 physics steps per 60-FPS frame (16.67 ms); the per-step time is reported, not summed with display'},
        reproduction={'relative_mass_norm_trajectory_difference':reproduction,'maximum_step_relative_difference_loaded':float(step_relative.max()) if step_relative.size else None,
            'tolerance':TOLERANCE,'reference':f'patient{PATIENT}_P2_time_{HZ}.npy','passed':reproduction<=TOLERANCE},
        minimum_quadrature_jacobian=minimum,
        memory={'maximum_private_GiB':peak['private']/GIB,'working_at_peak_GiB':peak['working_at_peak']/GIB,
            'minimum_system_available_GiB':(peak['available'] or 0)/GIB},
        contention_observed=contention,low_memory_observed=low_memory,single_session=len(sessions)==1,
        credited=complete and reproduction<=TOLERANCE and not contention and not low_memory and len(sessions)==1 and not history_missing,
        credit_rule='complete, reproduces the stored trajectory, no competing p2 process and >= 1 GiB available in every recorded check, '
            'one uninterrupted session; resumed runs keep the earlier checks but are reported, not credited as one isolated timing',
        display='not measured: FEM has no reduced-basis reconstruction; its display path is not part of this timing',
        scope='one machine, one run of 240 steps; planning-grade timing, not a hardware-independent cost')
    write(RESULT,result);return result


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--wait-for-chain');p.add_argument('--poll-seconds',type=float,default=300)
    p.add_argument('--available-gib',type=float,default=6);p.add_argument('--gpu-idle-mib',type=float,default=2600)
    p.add_argument('--wait-resources-seconds',type=float,default=3600)
    p.add_argument('--private-gb',type=float,default=10);p.add_argument('--reserve-gb',type=float,default=.5)
    p.add_argument('--skip-rom-retiming',action='store_true')
    a=p.parse_args()
    if a.wait_for_chain:
        print(json.dumps({'waiting_for_chain':a.wait_for_chain,'utc':utc()}),flush=True)
        state,chain=wait_for_chain(a.wait_for_chain,a.poll_seconds)
        if state!='complete':
            write(RESULT.with_name(RESULT.stem+'_not_run.json'),{'utc':utc(),'reason':f'{a.wait_for_chain} chain ended in state {state}; its next step is decided first',
                'stop_reason':chain.get('stop_reason')})
            print(json.dumps({'not_run':state,'stop_reason':chain.get('stop_reason')}),flush=True);return 3
    problems,info=wait_for_resources(a.available_gib,a.gpu_idle_mib,a.wait_resources_seconds)
    if problems:
        write(RESULT.with_name(RESULT.stem+'_not_run.json'),{'utc':utc(),'reason':'resources not free','problems':problems,**info})
        print(json.dumps({'not_run':problems}),flush=True);return 4
    with exclusive_campaign(LOCK):
        result=measure(a,info)
        if result['credited'] and not a.skip_rom_retiming:
            from .p2_method_comparison import run
            run(patient=PATIENT)
    print(json.dumps({k:result.get(k) for k in ('state','credited','physics_per_step','reproduction','memory','contention_observed')},indent=1),flush=True)
    return 0 if result['credited'] else 2


if __name__=='__main__':raise SystemExit(main())
