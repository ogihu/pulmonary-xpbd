"""Publish only verified physics; expose convergence/benchmark failures explicitly."""
import hashlib,json,shutil,subprocess,sys
from datetime import datetime,timezone
from pathlib import Path
import numpy as np
from .project import CODE,OUT,SOURCE,TARGET,compile_unity,check_status,unity_inputs
from .extended_reference_run import EXT
from .fast_fem_solver import engine_digest
from .nonlinear_reduced import physics_recipe_digest
from .reference_provenance import reference_current
from .extended_evidence import repeated_reference_valid


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text(encoding='utf-8')) if p.exists() else {}


def publish15():
    dynamic=read(EXT/'patient_15_cycles5_first_cycle_verified.json');cycles=read(EXT/'patient_15_cycles5_dt240_level0_gpu_gpu_amg.json');candidate=read(OUT/'patient_15_nonlinear_candidate.json')
    model=OUT/'patient_15_nonlinear_candidate_model.npz';gpu_files=('gpu_cuda_runtime.py','gpu_fem_backend.py','gpu_resident_cg.py','gpu_amg.py')
    gpu_sha=hashlib.sha256(b''.join((CODE/'src'/p).read_bytes() for p in gpu_files)).hexdigest()
    if not (dynamic.get('passed') and repeated_reference_valid(cycles,15) and reference_current(dynamic)
        and cycles.get('model_sha256')==candidate.get('model_sha256') and candidate.get('static_gates_pass') and dynamic.get('steps')==240 and dynamic.get('dt_seconds')==1/240
        and len(cycles.get('cycles_report',[]))==5 and all(c['relative_trajectory_l2']<=.01 for c in cycles['cycles_report'])
        and dynamic.get('model_sha256')==candidate.get('model_sha256')==sha(model)
        and dynamic.get('physics_recipe_sha256')==physics_recipe_digest() and dynamic.get('implementation_sha256')==engine_digest()
        and dynamic.get('gpu_implementation_sha256')==gpu_sha):return False
    destination=OUT/'patient_15_nonlinear_enriched_model.npz';old=read(OUT/'patient_15_nonlinear_enriched.json')
    if old.get('model_sha256')!=candidate['model_sha256']:
        for suffix in ('nonlinear_enriched_model.npz','nonlinear_enriched.json'):
            src=OUT/('patient_15_'+suffix)
            if src.exists():shutil.copy2(src,OUT/('patient_15_baseline11_'+suffix))
    static=dict(candidate,passed=True,all_full_force_residuals_pass=True,pressure_checks_are_blind=False,
        full_dynamic_FEM_validation=True,full_dynamic_validated=True,cases=[dict(r,relative_displacement_error_vs_full_nonlinear_FEM=r['relative_displacement_error'],basis_training_case=r['training_snapshot']) for r in candidate['cases']])
    # Keep experimental bookkeeping in the candidate receipt, not the active static result.
    for key in ('runtime_published','active_model_overwritten'):static.pop(key,None)
    dynamic.update(error_metric='exact_trajectory_comparison',extended_source='patient_15_cycles5_first_cycle_verified.json',extended_five_cycle_source='patient_15_cycles5_dt240_level0_gpu_gpu_amg.json')
    shutil.copy2(model,destination);(OUT/'patient_15_nonlinear_enriched.json').write_text(json.dumps(static,indent=2),encoding='utf-8');(OUT/'patient_15_nonlinear_transient.json').write_text(json.dumps(dynamic,indent=2),encoding='utf-8')
    subprocess.run([sys.executable,'-m','src.export_nonlinear_runtime','--patient','15'],cwd=CODE,check=True);return True


def publish_repeated_dynamic(patient):
    """Connect new full-FEM evidence to the same models actually exported to Unity."""
    tag=f'patient_{patient:02d}';cycles=read(EXT/f'{tag}_cycles5_dt240_level0_gpu_gpu_amg.json')
    first=read(EXT/f'{tag}_cycles5_first_cycle_verified.json');model=OUT/f'{tag}_nonlinear_enriched_model.npz'
    if not (repeated_reference_valid(cycles,patient) and first.get('passed') and reference_current(first)
        and first.get('steps')==240 and first.get('seconds')==1 and model.exists()
        and first.get('model_sha256')==cycles.get('model_sha256')==sha(model)):return False
    path=OUT/f'{tag}_nonlinear_transient.json';archive=OUT/f'{tag}_pre_extended_nonlinear_transient.json'
    if path.exists() and not archive.exists():shutil.copy2(path,archive)
    first.update(error_metric='exact_trajectory_comparison',extended_source=f'{tag}_cycles5_first_cycle_verified.json',
        extended_five_cycle_source=f'{tag}_cycles5_dt240_level0_gpu_gpu_amg.json')
    path.write_text(json.dumps(first,indent=2),encoding='utf-8')
    subprocess.run([sys.executable,'-m','src.export_nonlinear_runtime','--patient',str(patient)],cwd=CODE,check=True)
    return True


def main():
    result={'state':'running','clinical_validation':False,'gaps':[]}
    # Generate cross-language quality fixtures before compilation; candidate dt is
    # never substituted into the published default's accuracy certificate.
    subprocess.run([sys.executable,'-m','src.temporal_quality_audit'],cwd=CODE,check=True)
    result['temporal_quality_candidates']=read(EXT/'temporal_quality_candidates.json')
    result['sampled_dynamic_force_validation']=read(EXT/'sampled_dynamic_force_summary.json')
    force_cases=result['sampled_dynamic_force_validation'].get('cases',[])
    force_current=(len(force_cases)==4 and all(r.get('sampled_dynamic_force_gate_pass')
        and r.get('implementation_sha256')==sha(CODE/'src'/'dynamic_force_audit.py')
        and r.get('reference_implementation_sha256')==engine_digest()
        and r.get('model_sha256')==sha(OUT/f"patient_{r['patient_id']:02d}_nonlinear_enriched_model.npz") for r in force_cases))
    if not force_current:result['gaps'].append('Additional sampled dynamic force validation is missing, stale or failed')
    subprocess.run([sys.executable,'-m','src.run_verified_upgrade'],cwd=CODE,check=True);compile_unity()
    # Earlier exploratory audits overlapped preliminary performance trials.
    # Fresh serial runs below follow all preprocessing/checks, using unique labels
    # so completed checkpoints cannot masquerade as newly measured timings.
    result['performance_rerun_reason']='Fresh serial qualification after code/accuracy checks; exploratory timings are not final speed claims'
    for patient in (9,15):subprocess.run([sys.executable,'-m','src.fair_solver_benchmark','--patient',str(patient)],cwd=CODE,check=True)
    for trial in range(1,4):
        for backend,pre in (('cpu','lu'),('gpu','gpu_amg')):
            subprocess.run([sys.executable,'-m','src.extended_reference_run','--patient','52','--cycles','1','--backend',backend,
                '--preconditioner',pre,'--label',f'release{trial}'],cwd=CODE,check=True)
    subprocess.run([sys.executable,'-m','src.gpu_extended_benchmark','--patient','9','--repeats','3','--linear-cg'],cwd=CODE,check=True)
    dynamic=[]
    for patient in (15,9,42,52):
        d=read(EXT/f'patient_{patient:02d}_cycles5_dt240_level0_gpu_gpu_amg.json')
        row={k:d.get(k) for k in ('patient_id','state','passed','relative_trajectory_l2','peak_error_over_peak_reference','maximum_nodal_error_mm','cycles_report','full_nonlinear_FEM_seconds')}
        row['accepted_current_evidence']=repeated_reference_valid(d,patient);dynamic.append(row)
    result['five_cycle_tests']=dynamic
    if not all(d.get('accepted_current_evidence') for d in dynamic):result['gaps'].append('At least one five-cycle full-FEM comparison did not pass current evidence gates')
    result['time_convergence']=read(EXT/'full_FEM_time_convergence.json')
    if not result['time_convergence'].get('all_planned_complete'):result['gaps'].append('Full-FEM time-refinement study is incomplete')
    for case in result['time_convergence'].get('cases',[]):
        if not case.get('convergence_gate_pass'):result['gaps'].append(f"Patient {case['patient_id']} full-FEM time refinement did not meet 1% with decreasing error")
    result['mesh_convergence']={g:read(EXT/(g+'_full_FEM_mesh_convergence.json')) for g in ('tube','patient52')}
    for geometry,data in result['mesh_convergence'].items():
        if not data.get('consecutive_mesh_change_below_1pct'):result['gaps'].append(geometry+' mesh refinement did not meet 1%')
    result['fair_linear_comparisons']=[read(EXT/f'fair_linear_patient_{p:02d}.json') for p in (9,15)]
    for patient,comparison in zip((9,15),result['fair_linear_comparisons']):
        methods={r.get('method') for r in comparison.get('methods',[])}
        if methods!={'FEM_LU','FEM_CG_AMG','ROM','XPBD_scalar'}:result['gaps'].append(f'Patient {patient} fair linear comparison incomplete')
        # A failed XPBD budget is a reported limitation, not evidence of a speed advantage.
        if any(r.get('speedup_at_target_accuracy') is not None and not r.get('accuracy_gate_pass') for r in comparison.get('methods',[])):
            raise RuntimeError('Invalid speedup for a method that failed accuracy')
    pairs=[]
    for trial in range(1,4):
        files=[EXT/f'patient_52_cycles1_dt240_level0_{backend}_{pre}_release{trial}' for backend,pre in (('cpu','lu'),('gpu','gpu_amg'))]
        reports=[read(p.with_suffix('.json')) for p in files]
        if not all(r.get('passed') and reference_current(r) for r in reports):continue
        a,b=[np.load(Path(str(p)+'_fields.npz')) for p in files]
        if not np.allclose(a['times'],b['times']) or not np.array_equal(a['tets'],b['tets']):raise RuntimeError('Fair nonlinear cases differ')
        relative=float(np.linalg.norm(a['displacements']-b['displacements'])/np.linalg.norm(a['displacements']))
        pairs.append({'trial':trial,'CPU_FEM_seconds':reports[0]['full_nonlinear_FEM_seconds'],'GPU_FEM_seconds':reports[1]['full_nonlinear_FEM_seconds'],'sampled_field_relative_difference':relative})
    result['fair_nonlinear_pairs']=pairs
    if len(pairs)==3 and all(p['sampled_field_relative_difference']<=1e-5 for p in pairs):
        result['nonlinear_median_acceleration']=float(np.median([p['CPU_FEM_seconds'] for p in pairs])/np.median([p['GPU_FEM_seconds'] for p in pairs]))
    else:result['gaps'].append('Three accepted fair nonlinear timing pairs are missing')
    result['corrected_GPU_benchmark']=read(EXT/'patient_09_GPU_benchmark.json')
    if result['corrected_GPU_benchmark'].get('qualification_only') or not result['corrected_GPU_benchmark']:
        result['gaps'].append('Corrected GPU operator benchmark is incomplete')
    result['patient15_physics_published']=publish15()
    if not result['patient15_physics_published']:result['gaps'].append('Patient15 candidate publication gates did not pass')
    result['repeated_evidence_connected_to_runtime']={str(p):publish_repeated_dynamic(p) for p in (9,42,52)}
    if not all(result['repeated_evidence_connected_to_runtime'].values()):result['gaps'].append('Repeated full-FEM evidence could not be connected to every published model')
    subprocess.run([sys.executable,'-m','src.run_verified_upgrade'],cwd=CODE,check=True);compile_unity()
    if result['patient15_physics_published']:
        process=subprocess.run([sys.executable,'-m','src.patient_runtime_profile','--patient','15','--seconds','120','--warmup','15','--tag','patient15_120s_extended','--condition','no_concurrent_project_FEM','--build'],cwd=CODE)
        result['patient15_runtime_passed']=process.returncode==0
        if process.returncode:
            result['gaps'].append('Patient15 runtime performance gate failed; model withheld from default runtime')
            from .runtime_deployment import quarantine15
            quarantine15()
            compile_unity()
    # Model inventory changed, so update the ordinary runtime measurement fingerprint too.
    subprocess.run([sys.executable,'-m','src.patient_runtime_profile','--patient','42','--seconds','30','--warmup','5','--tag','patient42_extended_release_check','--condition','no_concurrent_project_FEM','--build'],cwd=CODE,check=True)
    active=read(OUT/'patient42_extended_release_check.json');active['input_sha256']=unity_inputs();(OUT/'patient_reduced_render.json').write_text(json.dumps(active,indent=2),encoding='utf-8')
    # Profiling-only: measure whether finer steps are practical before changing defaults.
    candidate=subprocess.run([sys.executable,'-m','src.patient_runtime_profile','--patient','15','--seconds','120','--warmup','15',
        '--tag','patient15_time960_candidate','--condition','no_concurrent_project_FEM','--candidate-hz','960'],cwd=CODE)
    result['time960_candidate_performance_passed']=candidate.returncode==0
    result['time960_candidate_performance']=read(OUT/'patient15_time960_candidate.json')
    result['time960_candidate_is_default']=False
    # Rendering/health scheduling changed, so an old-build 20-minute receipt is insufficient.
    process=subprocess.run([sys.executable,'-m','src.patient_runtime_profile','--patient','42','--seconds','1200','--warmup','60',
        '--tag','patient42_1200s_extended','--condition','no_concurrent_project_FEM'],cwd=CODE)
    result['current_build_20minute_runtime_passed']=process.returncode==0
    result['current_build_20minute_runtime']=read(OUT/'patient42_1200s_extended.json')
    if process.returncode:result['gaps'].append('Current-build twenty-minute runtime stability/performance gate failed')
    for module in ('src.validation_summary','src.write_upgrade_review'):subprocess.run([sys.executable,'-m',module],cwd=CODE,check=True)
    execution_complete=(all(d.get('state')=='complete' for d in dynamic)
        and result['time_convergence'].get('all_planned_complete',False)
        and all(d.get('state')=='complete' for d in result['mesh_convergence'].values())
        and all(len(d.get('methods',[]))==4 for d in result['fair_linear_comparisons'])
        and len(pairs)==3 and bool(result['corrected_GPU_benchmark']) and not result['corrected_GPU_benchmark'].get('qualification_only',False))
    result.update(state='complete',all_scientific_targets_met=not result['gaps'],current_status=check_status(),all_execution_complete=execution_complete)
    (EXT/'extended_finalization.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8');print(json.dumps({'state':result['state'],'gaps':result['gaps']}),flush=True)


if __name__=='__main__':
    from .campaign_lock import wait_for_exclusive
    with wait_for_exclusive(EXT/'validation_workload.lock'):main()
