"""Finish publication only after the running reference campaign completes."""
import argparse,json,subprocess,sys,time
from .project import OUT,CODE,SOURCE,unity_inputs,compile_unity,check_status


def main():
    p=argparse.ArgumentParser();p.add_argument('--max-wait-seconds',type=float,default=14400);a=p.parse_args()
    path=OUT/'multi_anatomy_finalization.json';record={'state':'waiting_for_full_reference_campaign','completed':False,'stages':[]}
    def save():path.write_text(json.dumps(record,indent=2),encoding='utf-8')
    def run(module,*args,allow_failure=False):
        result=subprocess.run([sys.executable,'-m',module,*args],cwd=CODE);record['stages'].append({'module':module,'arguments':args,'returncode':result.returncode});save()
        if result.returncode and not allow_failure:raise RuntimeError('Finalization stage failed: '+module)
    save();deadline=time.monotonic()+a.max_wait_seconds
    try:
        while time.monotonic()<deadline:
            campaign=json.loads((OUT/'multi_anatomy_campaign.json').read_text(encoding='utf-8'))
            if campaign.get('all_planned_stages_complete'):break
            time.sleep(5)
        else:raise TimeoutError('Reference campaign still incomplete; no success receipt issued')
        record['state']='certifying_and_testing';save()
        candidate=OUT/'patient_42_nonlinear_candidate.json'
        baseline=json.loads((OUT/'patient_42_nonlinear_transient.json').read_text(encoding='utf-8'))
        if candidate.exists() and baseline.get('passed'):
            if baseline.get('error_metric')!='certified_upper_bound':run('src.certify_enriched_candidate','--patient','42','--promote')
            run('src.export_nonlinear_runtime','--patient','42')
        largest_path=OUT/'patient_15_nonlinear_enriched.json'
        if largest_path.exists():
            largest=json.loads(largest_path.read_text(encoding='utf-8'))
            if not largest.get('all_full_force_residuals_pass'):
                run('src.adaptive_basis_candidate','--patient','15',allow_failure=True)
        run('src.operating_envelope_audit');run('src.nonlinear_time_refinement');run('src.run_verified_upgrade');compile_unity()
        profiled=[];runtime_failures=[]
        for pid in (9,42,52):
            if not (SOURCE/'Models'/f'PatientNonlinear_{pid:02d}.bytes').exists():continue
            tag=f'patient{pid:02d}_120s_no_project_FEM'
            args=['--patient',str(pid),'--seconds','120','--warmup','15','--tag',tag,'--condition','no_concurrent_project_FEM_or_Unity_editor_compile_during_measurement']
            if not profiled:args.append('--build')
            run('src.patient_runtime_profile',*args,allow_failure=True);profiled.append(pid)
            measurement=json.loads((OUT/(tag+'_receipt.json')).read_text(encoding='utf-8'))
            if not measurement.get('passed'):runtime_failures.append(pid)
            if pid==9:
                result=json.loads((OUT/(tag+'.json')).read_text(encoding='utf-8'));result['input_sha256']=unity_inputs()
                result['single_case_performance_scope']=True;result['window_hidden']=True
                (OUT/'patient_reduced_render.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
        run('src.runtime_hold_audit');run('src.validation_summary');run('src.write_upgrade_review')
        record.update(state='complete',completed=True,profiled_patient_ids=profiled,current_status=check_status(),
            runtime_gate_failures=runtime_failures,all_anatomies_or_clinical_validation_claimed=False)
        save();print(json.dumps(record),flush=True)
    except Exception as exc:
        record.update(state='failed',error=str(exc));save();raise


if __name__=='__main__':main()
