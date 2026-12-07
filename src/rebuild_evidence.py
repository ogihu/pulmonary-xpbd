"""Separate supported-runtime currency from unfinished new-reference acceptance."""
import json,os


def process_running(pid):
    """Read-only liveness check. None means unavailable, never assumed alive."""
    if not isinstance(pid,int) or pid<=0:return None
    if os.name=='nt':
        import ctypes as c
        kernel=c.WinDLL('kernel32',use_last_error=True)
        kernel.OpenProcess.argtypes=[c.c_uint,c.c_int,c.c_uint];kernel.OpenProcess.restype=c.c_void_p
        kernel.GetExitCodeProcess.argtypes=[c.c_void_p,c.POINTER(c.c_uint)];kernel.GetExitCodeProcess.restype=c.c_int
        kernel.CloseHandle.argtypes=[c.c_void_p];kernel.CloseHandle.restype=c.c_int
        handle=kernel.OpenProcess(0x1000,False,pid)
        if not handle:return False if c.get_last_error()==87 else None
        try:
            code=c.c_uint()
            return code.value==259 if kernel.GetExitCodeProcess(handle,c.byref(code)) else None
        finally:kernel.CloseHandle(handle)
    try:os.kill(pid,0);return True
    except ProcessLookupError:return False
    except PermissionError:return None


def summary(directory):
    def read(name):
        try:return json.loads((directory/name).read_text(encoding='utf-8'))
        except (OSError,ValueError):return {}
    progress=read('stepwise_progress.json')
    if not progress:return {'state':'not_started_or_status_unavailable','all_requested_work_complete':False}
    alive=process_running(progress.get('process_id'))
    recorded_state=progress.get('state');state=recorded_state
    if recorded_state in ('running','waiting_for_active_reference') and alive is False:state='interrupted'
    tube=read('tube_balanced_P2_convergence.json')
    patient=read('patient52_P2_spatial_convergence.json')
    temporal=read('patient52_P2_time_convergence.json')
    candidate=read('patient52_P2_candidate_validation.json')
    gpu=read('P2_GPU_qualification.json')
    gpu_cycles=read('P2_GPU_five_cycle_qualification.json')
    probe=read('bounded_step_probe_latest.json')
    probe_alive=process_running(probe.get('worker_pid')) if probe.get('state')=='running' else False
    probe_state=probe.get('state','not_started')
    if probe_state=='running' and probe_alive is False:probe_state='interrupted'
    streamed=read('P2_streamed_GPU_qualification.json')
    spatial_requalification=read('patient52_P2_spatial_requalification.json')
    spatial_requalification_current=False
    if spatial_requalification.get('state')=='complete' and spatial_requalification.get('passed'):
        from .p2_spatial_requalification import accepted_spatial
        spatial_requalification_current=accepted_spatial(patient,directory)
    streamed_current=False;gpu_current=False;gpu_cycles_current=False
    if streamed.get('state')=='complete' and streamed.get('passed'):
        from .p2_streamed_gpu import digest as streamed_digest
        streamed_current=streamed.get('implementation_sha256')==streamed_digest()
    if gpu or gpu_cycles:
        from .p2_gpu_qualification import digest as gpu_digest
        current_gpu_digest=gpu_digest()
        gpu_current=gpu.get('state')=='complete' and gpu.get('passed') is True and gpu.get('implementation_sha256')==current_gpu_digest
        gpu_cycles_current=gpu_cycles.get('state')=='complete' and gpu_cycles.get('passed') is True and gpu_cycles.get('implementation_sha256')==current_gpu_digest
    probe_history=[]
    for path in sorted((directory/'bounded_step_probes').glob('*/report.json')):
        try:attempt=json.loads(path.read_text(encoding='utf-8'))
        except (OSError,ValueError):continue
        probe_history.append({'report_file':str(path),'geometry':attempt.get('geometry','patient52'),
            'state':attempt.get('state'),'passed':attempt.get('passed',False),'reason':attempt.get('reason') or attempt.get('error'),
            'completed_step':attempt.get('worker_result',{}).get('completed_step'),
            'requested_steps':attempt.get('requested_steps',1),'runtime_model_modified':False})
    controls=[]
    for patient_id in (9,15):
        record=read(f'patient_{patient_id:02d}_XPBD_acceleration.json')
        if record:
            controls.append({'patient_id':patient_id,'linear_only':record.get('linear_only',True),
                'local_XPBD_accuracy_passed':record.get('local_acceleration',{}).get('accuracy_gate_pass') is True,
                'global_FEM_equivalent_fallback_used':record.get('global_fallback_used') is True,
                'combined_accuracy_policy_passed':record.get('accuracy_policy_passed') is True})
    # A running/failed record may retain intermediate booleans. Only a completed
    # record may be displayed as a reported scientific acceptance.
    def accepted(data):return data.get('state')=='complete' and data.get('passed') is True
    return {'state':state,'recorded_state':recorded_state,'process_observed_running':alive,
            'active_stage':None if state=='interrupted' else progress.get('active_stage'),
            'last_active_stage':progress.get('active_stage') or progress.get('interrupted_stage'),
            'latest_worker_message':progress.get('latest_worker_message'),
            'reported_tube_spatial_passed':accepted(tube),
            'reported_patient_spatial_passed':accepted(patient),
            'reported_patient_time_passed':accepted(temporal),
            'reported_ROM_static_and_five_cycle_passed':accepted(candidate),
            'reported_offline_GPU_qualification_passed':accepted(gpu),
            'reported_offline_GPU_five_cycle_passed':accepted(gpu_cycles),
            'linear_XPBD_controls':controls,
            'active_time_verification_backends':temporal.get('solver_backends',{}),
            'candidate_solver_backend':candidate.get('solver_backend'),
            'bounded_step_probe':probe,
            'active_probe_observation':{'state':probe_state,'worker_observed_running':probe_alive,
                'phase':probe.get('phase'),'event':probe.get('last_worker_event',{}).get('event'),
                'completed_step':probe.get('worker_result',{}).get('completed_step'),
                'full_time_resume_permitted':False,'Unity_candidate_deployed':False},
            'current_source_standard_GPU_qualification_passed':gpu_current,
            'current_source_standard_GPU_five_cycle_passed':gpu_cycles_current,
            'current_source_streamed_GPU_operator_and_short_dynamic_passed':streamed_current,
            'current_source_spatial_fields_requalified':spatial_requalification_current,
            'spatial_requalification':spatial_requalification,
            'bounded_probe_history':probe_history,
            'failed_or_blocked_stages':[r for r in progress.get('stages',[]) if r.get('accepted') is False],
            'runtime_promoted':candidate.get('runtime_promoted') is True,
            'all_requested_work_complete':progress.get('all_requested_work_complete') is True,
            'reported_results_are_not_an_independent_provenance_audit':True}
