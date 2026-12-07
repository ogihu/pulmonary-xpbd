"""Persistent stage-by-stage execution; completion and scientific acceptance differ."""
import hashlib,json,os,shutil,subprocess,sys,time
from datetime import datetime,timezone
from .project import CODE,OUT
from .extended_reference_run import EXT
from .fast_fem_solver import engine_digest
from .campaign_lock import exclusive_campaign
from .extended_evidence import repeated_reference_valid
from .reference_provenance import reference_current
from .cycle_archive import preserve_first_cycle


def main():
    EXT.mkdir(exist_ok=True);path=EXT/'extended_campaign_progress.json';env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
    state={'state':'running','process_id':os.getpid(),'client_date':'2026-10-27','started_utc':datetime.now(timezone.utc).isoformat(),'stages':[],
        'plan':{'patients':[15,9,42,52],'cycles':5,'period_seconds':1,'pressure_increment_mmhg':[0,10],'reset_between_cycles':False,
                'time_refinement_patients':[52,15],'time_frequencies_hz':[240,480,960],'mesh_studies':['tube','patient52'],
                'fair_linear_benchmark_patients':[9,15],'displacement_target':.01,'force_residual_target':.01},
        'all_execution_complete':False,'all_scientific_targets_met':False,'clinical_validation':False}
    def save():
        temporary=path.with_suffix('.tmp');temporary.write_text(json.dumps(state,indent=2),encoding='utf-8');temporary.replace(path)
    def run(stage,module,*args,accepted=None):
        state['active_stage']=stage;save();log=EXT/(stage+'.log');started=time.perf_counter()
        with log.open('w',encoding='utf-8') as output:
            rc=subprocess.run([sys.executable,'-m',module,*args],cwd=CODE,env=dict(env,PYTHONIOENCODING='utf-8'),stdout=output,stderr=subprocess.STDOUT).returncode
        ok=rc==0
        if accepted and ok:
            try:ok=bool(accepted())
            except (OSError,ValueError,KeyError):ok=False
        state['stages'].append({'stage':stage,'returncode':rc,'execution_complete':rc==0,'accepted':ok,'wall_seconds':time.perf_counter()-started,'log':log.name});save()
        return rc==0
    def read(name):
        # A reference process may still be replacing its final JSON during a poll.
        for attempt in range(20):
            try:return json.loads((EXT/name).read_text(encoding='utf-8'))
            except (OSError,ValueError):
                if attempt==19:raise
                time.sleep(.05)
    save()
    for patient in (15,9,42,52):
        name=f'patient_{patient:02d}_cycles5_dt240_level0_gpu_gpu_amg.json'
        # A previous driver may have exited while its reference child kept running.
        if (EXT/name).exists() and read(name).get('state')=='running':
            state['active_stage']=f'waiting_patient{patient}_existing_run';save();deadline=time.monotonic()+14400
            while time.monotonic()<deadline and read(name).get('state')=='running':time.sleep(5)
            if read(name).get('state')=='running':
                state.update(state='needs_attention',error=f'Existing patient {patient} reference has not finished; no duplicate launched');save();return
        previous=read(name) if (EXT/name).exists() else {}
        fresh=previous.get('state')=='complete' and reference_current(previous) and previous.get('experiment_sha256')==hashlib.sha256((CODE/'src'/'extended_reference_run.py').read_bytes()).hexdigest()
        if fresh:state['stages'].append({'stage':f'cycles_{patient:02d}','execution_complete':True,'accepted':repeated_reference_valid(previous,patient),'reused_current_run':True});save()
        else:run(f'cycles_{patient:02d}','src.extended_reference_run','--patient',str(patient),'--cycles','5','--backend','gpu','--preconditioner','gpu_amg',accepted=lambda n=name,p=patient:repeated_reference_valid(read(n),p))
        archived=preserve_first_cycle(EXT,patient)
        if patient==15 and archived:
            run('deploy_patient15','src.deploy_verified_case15',accepted=lambda:read('patient15_deployment.json').get('passed'))
    for patient in (52,15):
        for hz in (480,960):
            run(f'time_{patient:02d}_{hz}','src.extended_reference_run','--patient',str(patient),'--cycles','1','--dt',str(1/hz),'--backend','gpu','--preconditioner','gpu_amg')
    run('full_time_convergence','src.full_time_convergence',accepted=lambda:read('full_FEM_time_convergence.json').get('all_planned_complete') and all(c.get('convergence_gate_pass') for c in read('full_FEM_time_convergence.json').get('cases',[])))
    run('patient52_mesh','src.full_mesh_convergence','--geometry','patient52',accepted=lambda:read('patient52_full_FEM_mesh_convergence.json').get('consecutive_mesh_change_below_1pct'))
    run('tube_mesh','src.full_mesh_convergence','--geometry','tube',accepted=lambda:read('tube_full_FEM_mesh_convergence.json').get('consecutive_mesh_change_below_1pct'))
    for patient in (9,15):run(f'fair_linear_{patient:02d}','src.fair_solver_benchmark','--patient',str(patient))
    # Real repeats have unique labels: a completed checkpoint is never counted as a new timing trial.
    for trial in range(1,4):
        for backend,pre in (('cpu','lu'),('gpu','gpu_amg')):
            run(f'fair_nonlinear_{trial}_{backend}','src.extended_reference_run','--patient','52','--cycles','1','--backend',backend,'--preconditioner',pre,'--label',f'fair{trial}')
    run('corrected_GPU_benchmark','src.gpu_extended_benchmark','--patient','9','--repeats','3','--linear-cg')
    # Publication is a separate gated step, never inferred just from a process finishing.
    run('publish_and_verify','src.finalize_extended',accepted=lambda:read('extended_finalization.json').get('all_scientific_targets_met'))
    state.update(state='complete',active_stage=None,all_execution_complete=all(s['execution_complete'] for s in state['stages']),
        all_scientific_targets_met=all(s['accepted'] for s in state['stages']))
    save();print(json.dumps(state),flush=True)


if __name__=='__main__':
    try:
        with exclusive_campaign(EXT/'extended_campaign.lock'):main()
    except Exception as exc:
        if 'already running' not in str(exc):
            path=EXT/'extended_campaign_progress.json'
            state=json.loads(path.read_text(encoding='utf-8')) if path.exists() else {}
            state.update(state='failed',all_execution_complete=False,all_scientific_targets_met=False,error=str(exc))
            path.write_text(json.dumps(state,indent=2),encoding='utf-8')
        raise
