"""Three-stage repair campaign. No changing tolerance or publishing unaccepted P2 data."""
import hashlib,json,os,subprocess,sys,time
from datetime import datetime,timezone
from .project import CODE,OUT
from .extended_reference_run import EXT
from .campaign_lock import wait_for_exclusive
from .p2_spatial_campaign import NEW,implementation_digest


def read(path):return json.loads(path.read_text(encoding='utf-8')) if path.exists() else {}


def patient_resume_permitted(probe,expected_signature):
    result=probe.get('worker_result',{})
    return bool(probe.get('passed') is True and probe.get('geometry')=='patient52'
        and probe.get('full_time_resume_permitted') is True and result.get('geometry')=='patient52'
        and result.get('completed_step',0)>=30 and result.get('checkpoint_signature')==expected_signature)


def main():
    NEW.mkdir(exist_ok=True);path=NEW/'stepwise_progress.json'
    state={'state':'waiting_for_active_reference','process_id':os.getpid(),'started_utc':datetime.now(timezone.utc).isoformat(),
        'stages':[],'all_requested_work_complete':False,'runtime_promoted':False,'threshold':.01}
    def save():
        temporary=path.with_suffix('.tmp');temporary.write_text(json.dumps(state,indent=2),encoding='utf-8');temporary.replace(path)
    def run(stage,module,*args,accepted=None):
        state.update(state='running',active_stage=stage);save();started=time.perf_counter();log=NEW/(stage+'.log')
        with log.open('a',encoding='utf-8') as output:
            output.write('\n'+json.dumps({'new_stage_run_utc':datetime.now(timezone.utc).isoformat(),'module':module,'arguments':args})+'\n');output.flush()
            process=subprocess.Popen([sys.executable,'-u','-m',module,*args],cwd=CODE,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
                env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',PYTHONIOENCODING='utf-8'),text=True,encoding='utf-8')
            for line in process.stdout:
                output.write(line);output.flush();state['latest_worker_message']=line.strip()[:1500];save()
            rc=process.wait()
        ok=rc==0 and (accepted() if accepted else True)
        state['stages'].append({'stage':stage,'execution_complete':rc==0,'accepted':bool(ok),'returncode':rc,'wall_seconds':time.perf_counter()-started,'log':log.name});save()
        return bool(ok)
    save()
    with wait_for_exclusive(EXT/'extended_campaign.lock',timeout_seconds=43200):
        with wait_for_exclusive(EXT/'validation_workload.lock',timeout_seconds=43200):
            state.update(state='running',active_stage='unit_tests');save()
            with (NEW/'rebuild_tests.log').open('a',encoding='utf-8') as output:
                output.write('\nRebuild test run '+datetime.now(timezone.utc).isoformat()+'\n');output.flush()
                tests=subprocess.run([sys.executable,'-m','pytest','tests','-q'],cwd=CODE,stdout=output,stderr=subprocess.STDOUT)
            if tests.returncode:state.update(state='failed_tests',error='See rebuild_tests.log');save();return
            state['uniform_tube_diagnostic']=read(NEW/'tube_P2_spatial_convergence.json');save()
            run('1_tube_balanced_spatial','src.balanced_p2_convergence',accepted=lambda:read(NEW/'tube_balanced_P2_convergence.json').get('passed'))
            run('1_patient52_spatial','src.p2_spatial_campaign','--geometry','patient52','--max-level','2','--memory-budget-gb','8',
                accepted=lambda:read(NEW/'patient52_P2_spatial_convergence.json').get('passed'))
            controls=[read(NEW/f'patient_{p:02d}_XPBD_acceleration.json') for p in (9,15)]
            if all(d.get('accuracy_policy_passed') for d in controls):
                state['stages'].append({'stage':'2_XPBD_convergence','execution_complete':True,'accepted':True,'reused_current_control_results':True});save()
            else:run('2_XPBD_convergence','src.qualify_accelerated_xpbd',accepted=lambda:all(read(NEW/f'patient_{p:02d}_XPBD_acceleration.json').get('accuracy_policy_passed') for p in (9,15)))
            spatial=read(NEW/'patient52_P2_spatial_convergence.json')
            probe=read(NEW/'bounded_step_probe_latest.json')
            expected_signature=None
            if spatial.get('passed') and probe.get('geometry')=='patient52' and probe.get('passed'):
                from .p2_temporal_gate import digest as temporal_digest
                artifact=NEW/f"patient52_P2_level{spatial['current_level']}.npz"
                with artifact.open('rb') as source:source_hash=hashlib.file_digest(source,'sha256').hexdigest()
                expected_signature=hashlib.sha256((temporal_digest()+source_hash).encode()).hexdigest()
            if spatial.get('passed') and patient_resume_permitted(probe,expected_signature):
                run('3_converged_reference_ROM_and_cycles','src.p2_candidate_run',accepted=lambda:read(NEW/'patient52_P2_candidate_validation.json').get('passed'))
            elif spatial.get('passed'):
                state['stages'].append({'stage':'3_converged_reference_ROM_and_cycles','execution_complete':False,'accepted':False,
                    'reason':'Bounded step-25 and short-segment resource qualification required before full temporal resume'});save()
            else:
                state['stages'].append({'stage':'3_converged_reference_ROM_and_cycles','execution_complete':False,'accepted':False,'reason':'Converged patient52 spatial reference not yet established; no ROM fabricated or published'});save()
            state['existing_current_build_20minute_test']=read(OUT/'patient42_1200s_extended_receipt.json')
            state['candidate']=read(NEW/'patient52_P2_candidate_validation.json')
            # Synchronize/recheck the supported app without substituting candidate data.
            run('supported_app_checks','src.run_verified_upgrade')
            state.update(state='audits_finished_pending_remaining_gates',active_stage=None,
                all_numerical_stages_passed=all(s['accepted'] for s in state['stages']),
                all_requested_work_complete=False,runtime_promoted=False,
                remaining=['Any failed spatial or solver gate remains a failure','P2 Unity integration/performance requires accepted candidate evidence'])
            save()


if __name__=='__main__':
    try:main()
    except Exception as exc:
        path=NEW/'stepwise_progress.json';state=read(path);state.update(state='failed',all_requested_work_complete=False,error=str(exc));path.write_text(json.dumps(state,indent=2),encoding='utf-8');raise
