"""Bounded checkpoint replay. Original traces, solver files and signatures stay intact."""
import argparse,hashlib,inspect,json,os,shutil,subprocess,sys,time,traceback,uuid
from datetime import datetime,timezone
from pathlib import Path

CODE=Path(__file__).resolve().parents[1]
NEW=CODE.parent/'03_분석결과'/'11_convergence_rebuild'


def write(path,data):
    temporary=path.with_suffix('.tmp');temporary.write_text(json.dumps(data,indent=2),encoding='utf-8')
    for attempt in range(40):
        try:temporary.replace(path);return
        except PermissionError:
            # Windows readers/virus scanners can briefly deny delete sharing.
            if attempt==39:raise
            time.sleep(.05)


def read(path):
    try:return json.loads(path.read_text(encoding='utf-8'))
    except (OSError,ValueError):return {}


def file_hash(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(1024**2),b''):h.update(block)
    return h.hexdigest()


# These passes stored the displacement evidence before block storage. The assembled
# P1 entries are unchanged. A later change to the residual, material, boundary, or
# matrix entries must remove the old hashes instead of extending this list.
PRIOR_PATIENT_SPATIAL_DIGEST='d113ec3300ca0f04f6c506c63670af323f239d1ad9972251918e1108acff0234'
PRIOR_TUBE_DIGEST='c76e2228aaf26d56e57f099e8b7322805bf0a2f4eb1b26c34bbe249c3f44c7cd'


def reference_record_current(record,current,previous):
    return bool(record.get('passed') and record.get('implementation_sha256') in (current,previous))


def analytical_rest_checkpoint(index,displacement,velocity):
    import numpy as np
    displacement=np.asarray(displacement);velocity=np.asarray(velocity)
    return bool(index==24 and displacement.shape==velocity.shape and displacement.size
        and not np.any(displacement) and not np.any(velocity))


class OperatorTimings:
    def __init__(self,on_progress=None):
        self.values={};self.on_progress=on_progress;self.last_progress=time.monotonic()
    def wrap(self,name,function):
        def call(*args,**kwargs):
            started=time.perf_counter()
            try:return function(*args,**kwargs)
            finally:
                record=self.values.setdefault(name,{'calls':0,'seconds':0.})
                record['calls']+=1;record['seconds']+=time.perf_counter()-started
                if self.on_progress and time.monotonic()-self.last_progress>=10:
                    self.last_progress=time.monotonic();self.on_progress(self.values)
        return call
    def attach(self,reference):
        from scipy.sparse.linalg import LinearOperator
        b=reference.backend
        for name in ('evaluate','tangent','mass_action'):setattr(b,name,self.wrap(name,getattr(b,name)))
        pre=reference.pre
        reference.pre=LinearOperator(reference.shape,matvec=self.wrap('preconditioner',pre.matvec),dtype=float)


class NewtonObserver:
    """Observe Python loop boundaries without changing the numerical function."""
    def __init__(self,function,emit):
        self.code=function.__code__;self.emit=emit;source,start=inspect.getsourcelines(function)
        markers={'residual,norm,j=equation(value)':'newton_begin',
            'if not np.isfinite(residual)':'newton_residual',
            'delta,info=':'linear_solve_begin','if info:raise':'linear_solve_end'}
        self.lines={start+i:event for i,line in enumerate(source) for marker,event in markers.items() if marker in line}
    def global_trace(self,frame,event,arg):
        return self.local_trace if frame.f_code is self.code else None
    def local_trace(self,frame,event,arg):
        if event=='line' and frame.f_lineno in self.lines:
            values=frame.f_locals;record={'event':self.lines[frame.f_lineno],
                'newton_iteration':values.get('iteration'),'matvecs':values.get('matvecs')}
            if self.lines[frame.f_lineno]=='newton_residual':record['relative_force_residual']=float(values['norm'])
            self.emit(record)
        return self.local_trace
    def __enter__(self):self.previous=sys.gettrace();sys.settrace(self.global_trace);return self
    def __exit__(self,*args):sys.settrace(self.previous)


def worker(folder,token,geometry,steps,resume_from,gpu_preconditioner,streamed_gpu=False,block_preconditioner=False):
    status={'token':token,'pid':os.getpid(),'phase':'waiting_for_supervisor'}
    def emit(record):
        status.update(record,utc=datetime.now(timezone.utc).isoformat());write(folder/'worker_status.json',status)
        with (folder/'events.jsonl').open('a',encoding='utf-8') as log:log.write(json.dumps(status)+'\n')
    emit({})
    deadline=time.monotonic()+30
    while not (folder/'permit').exists():
        if time.monotonic()>deadline:raise TimeoutError('Supervisor permission was not issued')
        time.sleep(.05)
    try:
        emit({'phase':'initializing'})
        import numpy as np
        import scipy,pyamg,numba
        from .bounded_process import memory_sample
        from .p2_temporal_gate import digest
        from .p2_spatial_campaign import implementation_digest
        from .p2_solver_backend import QualifiedQuadraticDynamic
        from .p2_dynamic import QuadraticDynamic
        from .patient_reduced import pressure_protocol
        from .vtk_loader import MMHG_TO_PA
        from .initialization_observer import reference_initialization_observer
        initialization=reference_initialization_observer(emit)
        if geometry=='patient52':
            spatial=read(NEW/'patient52_P2_spatial_convergence.json')
            if not reference_record_current(spatial,implementation_digest(),PRIOR_PATIENT_SPATIAL_DIGEST):raise RuntimeError('Spatial reference is not current')
            artifact=NEW/f"patient52_P2_level{spatial['current_level']}.npz"
            signature=hashlib.sha256((digest()+file_hash(artifact)).encode()).hexdigest()
        else:
            from .balanced_p2_convergence import digest as tube_digest
            spatial=read(NEW/'tube_balanced_P2_convergence.json')
            if not reference_record_current(spatial,tube_digest(),PRIOR_TUBE_DIGEST):raise RuntimeError('Tube comparison is not current')
            artifact=NEW/'tube_balanced_P2_level2.npz'
            signature=hashlib.sha256((digest()+file_hash(artifact)+'control-tube-level2-fixed-grid').encode()).hexdigest()
        base_signature=signature
        if streamed_gpu:
            from .p2_streamed_gpu import digest as streamed_digest
            if block_preconditioner and not read(NEW/'P2_streamed_GPU_qualification.json').get('block_preconditioner_qualified'):
                raise RuntimeError('Standalone block Jacobi did not pass qualification; no patient execution permitted')
            streamed_initial_digest=streamed_digest()
            signature=hashlib.sha256((signature+streamed_initial_digest).encode()).hexdigest()
            if block_preconditioner:signature=hashlib.sha256((signature+'block_Jacobi_inertial_auxiliary').encode()).hexdigest()
        if gpu_preconditioner:
            if geometry!='control-tube':raise RuntimeError('Experimental preconditioner is restricted to the control probe')
            from .gpu_preconditioner_probe import digest as preconditioner_digest
            signature=hashlib.sha256((signature+preconditioner_digest()).encode()).hexdigest()
        u=v=None;index=24
        if resume_from:
            previous=resume_from.resolve()
            if not previous.is_relative_to((NEW/'bounded_step_probes').resolve()):raise RuntimeError('Resume folder must belong to bounded probes')
            parent_report=read(previous/'report.json')
            if parent_report.get('passed') is not True or parent_report.get('geometry')!=geometry:raise RuntimeError('Resume probe was not accepted for this geometry')
            checkpoint=previous/'probe_checkpoint.npz'
        elif geometry=='patient52':checkpoint=NEW/'patient52_P2_time_240_checkpoint.npz'
        else:checkpoint=None
        analytical_rest_reused=False;stored_signature=None
        if checkpoint:
            with np.load(checkpoint) as data:
                stored_signature=str(data['signature']);index=int(data['index']);u=np.array(data['u']);v=np.array(data['v'])
            if stored_signature!=signature:
                if not analytical_rest_checkpoint(index,u,v):raise RuntimeError('Checkpoint signature mismatch; no data overwritten')
                analytical_rest_reused=True
        if index<24 or index+steps>36:raise RuntimeError('Bounded replay is restricted to the initial loading segment')
        emit({'checkpoint_signature':signature,'stored_checkpoint_signature':stored_signature,
            'analytical_rest_checkpoint_reused':analytical_rest_reused,'checkpoint_step':index,
            'environment':{'python':sys.version,'numpy':np.__version__,'scipy':scipy.__version__,
                'pyamg':pyamg.__version__,'numba':numba.__version__}})
        with initialization.stage('artifact_array_loading'):
            with np.load(artifact) as data:args=tuple(data[k] for k in ('corner_rest','corner_tets','corner_faces','corner_fixed'))
        streamed_accelerator=None
        with initialization, initialization.stage('reference_initialization'):
            if streamed_gpu:
                if block_preconditioner:
                    from .p2_block_preconditioner import dynamic_reference
                else:from .p2_p_multigrid import dynamic_reference
                reference=dynamic_reference(*args,dt=1/240)
            else:reference=QualifiedQuadraticDynamic(*args,dt=1/240)
            if streamed_gpu:
                from .p2_streamed_gpu import attach
                with initialization.stage('streamed_GPU_tangent_initialization'):
                    streamed_accelerator=attach(reference)
        preconditioner=None
        try:
            if not streamed_gpu and reference.solver_backend!='FP64_GPU_P2_tangent_CPU_residual_and_GMRES':
                raise RuntimeError('Qualified GPU was not selected: '+reference.backend_selection_reason)
            if gpu_preconditioner:
                from .gpu_preconditioner_probe import attach
                preconditioner=attach(reference)
            if u is not None:
                if u.shape!=reference.u.shape or v.shape!=reference.v.shape:raise RuntimeError('Checkpoint dimensions differ')
                reference.u=u;reference.v=v
            timings=OperatorTimings(lambda values:emit({'event':'operator_progress',
                'operator_timings':values,'memory':memory_sample(os.getpid())}));timings.attach(reference)
            emit({'initial_state_origin':'verified_checkpoint' if checkpoint else 'analytic_zero_load_rest_for_control_geometry'})
            records=[];passed=True
            for current_step in range(index+1,index+steps+1):
                pressure=10*MMHG_TO_PA*pressure_protocol(current_step/240,'filtered_release')
                emit({'phase':'step','step':current_step,'pressure_mmhg':pressure/MMHG_TO_PA,'solver_backend':reference.solver_backend})
                started=time.perf_counter()
                def observe(record):emit(dict(record,step_elapsed_seconds=time.perf_counter()-started,
                    memory=memory_sample(os.getpid()),operator_timings=timings.values))
                with NewtonObserver(QuadraticDynamic.advance,observe):metrics=reference.advance(pressure)
                passed=bool(passed and (metrics['relative_force_residual']<=1e-7 or metrics['absolute_force_residual_N']<=1e-12)
                    and metrics['minimum_quadrature_jacobian']>0 and np.isfinite(reference.u).all() and np.isfinite(reference.v).all())
                if not passed:raise RuntimeError('Step failed the unchanged force/Jacobian gate')
                temporary=folder/'probe_checkpoint_temporary.npz'
                np.savez_compressed(temporary,signature=signature,index=current_step,u=reference.u,v=reference.v,
                    minimum=metrics['minimum_quadrature_jacobian'],analytical_rest_steps=24)
                temporary.replace(folder/'probe_checkpoint.npz')
                records.append({'step':current_step,'step_seconds':time.perf_counter()-started,'metrics':metrics,
                    'cumulative_operator_timings':json.loads(json.dumps(timings.values))})
                write(folder/'completed_steps.json',{'records':records,'checkpoint_step':current_step,'numerical_signature':signature})
                emit({'phase':'between_steps','completed_step':current_step})
            if streamed_gpu and streamed_digest()!=streamed_initial_digest:
                raise RuntimeError('Streamed numerical source changed during replay')
            result={'passed':passed,'completed_step':current_step,'records':records,
                'metrics':metrics,'solver_backend':reference.solver_backend,'checkpoint_signature':signature,'geometry':geometry,
                'base_equation_signature':base_signature,'experimental_GPU_preconditioner':gpu_preconditioner,
                'experimental_streamed_GPU':streamed_gpu,
                'experimental_block_preconditioner':block_preconditioner,
                'operator_timings':timings.values,
                'original_checkpoint_modified':False,'full_time_convergence_passed':False,'instrumented':True}
            write(folder/'worker_result.json',result);emit({'phase':'finished','passed':passed})
        finally:
            if preconditioner:preconditioner.close()
            if streamed_accelerator:streamed_accelerator.close()
            if hasattr(reference,'close'):reference.close()
    except BaseException as exc:
        write(folder/'worker_result.json',{'passed':False,'error':str(exc),'error_type':type(exc).__name__,
            'resource_exhaustion':isinstance(exc,MemoryError),'traceback':traceback.format_exc()})
        emit({'phase':'failed','error':str(exc)});raise


def supervise(args):
    from .bounded_process import OwnedJob,memory_sample,budget_reason,GIB
    from .campaign_lock import exclusive_campaign
    identifier=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'_'+uuid.uuid4().hex[:8]
    folder=NEW/'bounded_step_probes'/identifier;folder.mkdir(parents=True)
    for name in ('p2_step_probe.py','bounded_process.py','initialization_observer.py','p2_streamed_gpu.py','p2_chunked_state.py','p2_inertial_preconditioner.py','p2_block_preconditioner.py','p2_gpu_recomputed_state.py','p2_p_multigrid.py'):
        shutil.copy2(Path(__file__).with_name(name),folder/(name+'.snapshot'))
    report={'state':'starting','passed':False,'supervisor_pid':os.getpid(),'run_directory':str(folder),
        'geometry':args.geometry,'requested_steps':args.steps,'resume_from':str(args.resume_from) if args.resume_from else None,
        'experimental_GPU_preconditioner':args.gpu_preconditioner,
        'experimental_streamed_GPU':args.streamed_gpu,
        'experimental_block_preconditioner':args.block_preconditioner,
        'probe_source_sha256':file_hash(Path(__file__)),'start_utc':datetime.now(timezone.utc).isoformat(),
        'supervision_source_sha256':file_hash(Path(__file__).with_name('bounded_process.py')),
        'initialization_observer_sha256':file_hash(Path(__file__).with_name('initialization_observer.py')),
        'setup_budget_seconds':args.setup_seconds,'step_budget_seconds':args.step_seconds,
        'private_budget_GiB':args.private_gb,'working_budget_GiB':args.working_gb,'system_reserve_GiB':args.reserve_gb,
        'canonical_time_trace_modified':False,'full_time_resume_permitted':False}
    def save():write(folder/'report.json',report);write(NEW/'bounded_step_probe_latest.json',report)
    save();process=None;job=None;begin=time.monotonic();phase_begin=begin;phase=None;worker_pid=None
    try:
        with exclusive_campaign(NEW.parent/'10_extended_verification'/'extended_campaign.lock'):
            with exclusive_campaign(NEW.parent/'10_extended_verification'/'validation_workload.lock'):
                job=OwnedJob(int(args.private_gb*GIB))
                with (folder/'worker_output.log').open('a',encoding='utf-8') as log:
                    command=[sys.executable,'-u','-m','src.p2_step_probe','--worker',str(folder),'--token',identifier,
                        '--geometry',args.geometry,'--steps',str(args.steps)]
                    if args.resume_from:command+=['--resume-from',str(args.resume_from)]
                    if args.gpu_preconditioner:command+=['--gpu-preconditioner']
                    if args.streamed_gpu:command+=['--streamed-gpu']
                    if args.block_preconditioner:command+=['--block-preconditioner']
                    process=subprocess.Popen(command,
                        cwd=CODE,stdout=log,stderr=subprocess.STDOUT,creationflags=subprocess.CREATE_NO_WINDOW,
                        env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',PYTHONIOENCODING='utf-8'))
                    job.add(process.pid);report['launcher_pid']=process.pid;save()
                    last_step=None;last_console=0.
                    while process.poll() is None:
                        status=read(folder/'worker_status.json')
                        if status:
                            if status.get('token')!=identifier:raise RuntimeError('Worker ownership token mismatch')
                            if worker_pid is None:
                                worker_pid=int(status['pid']);job.add(worker_pid)
                                report['worker_pid']=worker_pid;(folder/'permit').write_text(identifier,encoding='ascii')
                            if status.get('phase')!=phase or status.get('step')!=last_step:
                                phase=status.get('phase');phase_begin=time.monotonic()
                                last_step=status.get('step')
                            report['phase']=phase;report['last_worker_event']=status
                        sample=memory_sample(worker_pid or process.pid)
                        if time.monotonic()-last_console>=10 and worker_pid:
                            last_console=time.monotonic()
                            print(json.dumps({'kind':'bounded_probe_progress','geometry':args.geometry,
                                'phase':phase,'step':status.get('step'),'event':status.get('event'),
                                'newton_iteration':status.get('newton_iteration'),
                                'elapsed_seconds':time.monotonic()-begin,
                                'system_available_GiB':sample.get('system_available_bytes',0)/GIB,
                                'private_GiB':sample.get('private_bytes',0)/GIB}),flush=True)
                        if sample:
                            report['last_memory']=sample
                            for key in ('working_bytes','private_bytes','peak_working_bytes','peak_commit_bytes'):
                                report['maximum_'+key]=max(report.get('maximum_'+key,0),sample[key])
                            for stage in status.get('initialization_active_stages',[]) if phase=='initializing' else []:
                                peak=report.setdefault('initialization_stage_peaks',{}).setdefault(stage,{})
                                for key in ('working_bytes','private_bytes','peak_commit_bytes'):
                                    peak[key]=max(peak.get(key,0),sample[key])
                                peak['minimum_system_available_bytes']=min(peak.get('minimum_system_available_bytes',sample['system_available_bytes']),sample['system_available_bytes'])
                            with (folder/'memory.jsonl').open('a',encoding='utf-8') as memory:memory.write(json.dumps(dict(sample,elapsed=time.monotonic()-begin))+'\n')
                        limit=args.step_seconds if phase=='step' else args.setup_seconds
                        reason=budget_reason(sample,time.monotonic()-phase_begin,limit,int(args.private_gb*GIB),int(args.working_gb*GIB),int(args.reserve_gb*GIB))
                        if time.monotonic()-begin>args.setup_seconds+args.steps*args.step_seconds+30:reason='total_wall_time_budget'
                        if reason:
                            report.update(state='budget_exceeded',reason=reason);save();job.stop();process.wait(timeout=10);break
                        report.update(state='running',elapsed_seconds=time.monotonic()-begin);save();time.sleep(.5)
                    result=read(folder/'worker_result.json');report.update(exit_code=process.wait(),worker_result=result)
                    if report['state']!='budget_exceeded':
                        passed=process.returncode==0 and result.get('passed') is True
                        report.update(state='passed' if passed else 'failed',passed=passed,
                            short_segment_only_permitted=passed,full_time_resume_permitted=False)
                        if result.get('resource_exhaustion'):
                            report.update(state='budget_exceeded',reason='memory_allocation_or_job_commit_limit')
    except BaseException as exc:
        report.update(state='supervisor_failed',error=str(exc),passed=False)
        if job:job.stop()
    finally:
        if job:job.close()
        report.update(end_utc=datetime.now(timezone.utc).isoformat(),elapsed_seconds=time.monotonic()-begin);save()
    print(json.dumps(report),flush=True)
    return 0 if report['passed'] else 1


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--worker',type=Path);parser.add_argument('--token')
    parser.add_argument('--geometry',choices=('patient52','control-tube'),default='patient52')
    parser.add_argument('--steps',type=int,default=1);parser.add_argument('--resume-from',type=Path)
    parser.add_argument('--gpu-preconditioner',action='store_true')
    parser.add_argument('--streamed-gpu',action='store_true')
    parser.add_argument('--block-preconditioner',action='store_true')
    parser.add_argument('--setup-seconds',type=float,default=300);parser.add_argument('--step-seconds',type=float,default=120)
    parser.add_argument('--private-gb',type=float,default=10);parser.add_argument('--working-gb',type=float,default=8)
    parser.add_argument('--reserve-gb',type=float,default=1);args=parser.parse_args()
    if args.block_preconditioner and not args.streamed_gpu:parser.error('Block preconditioning requires the qualified streamed GPU path')
    if args.worker:worker(args.worker,args.token,args.geometry,args.steps,args.resume_from,args.gpu_preconditioner,args.streamed_gpu,args.block_preconditioner);return 0
    if not 1<=args.steps<=6:parser.error('Only one step or a short segment up to six steps is allowed')
    if min(args.setup_seconds,args.step_seconds,args.private_gb,args.working_gb,args.reserve_gb)<=0:parser.error('Budgets must be positive')
    return supervise(args)


if __name__=='__main__':raise SystemExit(main())
