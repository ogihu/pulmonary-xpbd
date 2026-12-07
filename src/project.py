"""Single entry point for the supported verification and Unity workflow.

Historical calibration/cohort modules remain reproducible but are not called by
this workflow. Never infer patient validity from the engineering tube tests.
"""
from pathlib import Path
from datetime import datetime, timezone
import argparse
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys

CODE=Path(__file__).resolve().parents[1]
ROOT=CODE.parent
OUT=ROOT/'03_분석결과'/'09_verified_upgrade'
SOURCE=ROOT/'PulseOrganSim'/'Assets'
TARGET=ROOT/'PulseXPBD_Standalone'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def assets():
    """Canonical source to runtime destination; explicit supported assets only."""
    pairs=[]
    for folder,names in {
        'Scripts':('VerifiedTetStepper.cs','VerifiedTubeRuntime.cs','PairedInflationPanel.cs','RuntimePerformanceCheck.cs','PatientLinearRuntime.cs','PatientReducedRuntime.cs','PatientNonlinearSolver.cs','PatientRuntimeMonitor.cs'),
        'Editor':('VerifiedUpgradeCheck.cs','PatientRuntimeCheck.cs','PatientReducedCheck.cs','PatientNonlinearCheck.cs'),
        'Models':('VerifiedTubeModel.json','VerifiedTubeFixture.json','MeasuredPAP.json','PairedInflation.json','PopulationProfile.json')}.items():
        for name in names:pairs.append((SOURCE/folder/name,TARGET/'Assets'/folder/name))
    for name in ('VerifiedTubeModel.json','MeasuredPAP.json','PairedInflation.json','PopulationProfile.json'):
        pairs.append((SOURCE/'Models'/name,TARGET/'Assets'/'StreamingAssets'/'Models'/name))
    pairs.append((SOURCE/'Models'/'PatientRuntime.bytes',TARGET/'Assets'/'StreamingAssets'/'Models'/'PatientRuntime.bytes'))
    pairs.append((SOURCE/'Models'/'PatientReduced.bytes',TARGET/'Assets'/'StreamingAssets'/'Models'/'PatientReduced.bytes'))
    if (SOURCE/'Models'/'TemporalQualityFixture.json').exists():
        pairs.append((SOURCE/'Models'/'TemporalQualityFixture.json',TARGET/'Assets'/'StreamingAssets'/'Models'/'TemporalQualityFixture.json'))
    if (SOURCE/'Models'/'PatientNonlinear.bytes').exists():
        pairs.append((SOURCE/'Models'/'PatientNonlinear.bytes',TARGET/'Assets'/'StreamingAssets'/'Models'/'PatientNonlinear.bytes'))
    for path in sorted((SOURCE/'Models').glob('PatientNonlinear*.bytes')):
        if path.name!='PatientNonlinear.bytes':pairs.append((path,TARGET/'Assets'/'StreamingAssets'/'Models'/path.name))
    return pairs


def unity_inputs():
    paths=[p for _,p in assets()]
    paths.extend((TARGET/'Assets'/'Scripts'/'StandaloneBoot.cs',
        TARGET/'Assets'/'Editor'/'PrepareStandalone.cs',TARGET/'Packages'/'manifest.json'))
    paths.append(TARGET/'Assets'/'Editor'/'BuildResearchPlayer.cs')
    return {str(p.relative_to(ROOT)):sha(p) for p in paths}


def read(name):
    return json.loads((OUT/name).read_text(encoding='utf-8'))


def validate_patient_agreement(agreement, exported, runtime_path):
    """A copied signature alone cannot validate altered bytes or invalid errors."""
    error=agreement.get('relative_displacement_error')
    return bool(agreement.get('passed') is True
        and isinstance(error,(int,float)) and math.isfinite(error) and 0<=error<=1e-6
        and agreement.get('steps')==3 and agreement.get('includes_nodal_force') is True
        and agreement.get('problem_sha256')==exported['problem_contract']['problem_sha256']
        and runtime_path.is_file() and sha(runtime_path)==exported.get('binary_sha256'))


def reduced_agreement_valid(agreement,model,path):
    error=agreement.get('relative_trace_error')
    return bool(agreement.get('passed') is True and model.get('passed') is True
        and isinstance(error,(int,float)) and math.isfinite(error) and 0<=error<=1e-10
        and agreement.get('steps')==240 and agreement.get('all_nodes_Z_fixed') is False
        and agreement.get('problem_sha256')==model['problem_contract']['problem_sha256']
        and path.is_file() and sha(path)==model.get('binary_sha256'))


def check_status():
    problems=[]
    render_current=False
    try:
        pipeline=read('pipeline_status.json')
        if pipeline.get('python_tests')!='passed':problems.append('Python 검사 미완료')
        for relative,expected in pipeline.get('input_sha256',{}).items():
            path=ROOT/relative
            if not path.exists() or sha(path)!=expected:problems.append('검사 후 변경됨: '+relative)
        if not pipeline.get('input_sha256'):problems.append('검사 입력 지문 없음')
        for source,destination in assets():
            if not destination.exists() or sha(source)!=sha(destination):
                problems.append('Unity 동기화 필요: '+str(destination.relative_to(ROOT)))
        receipt=read('unity_build_receipt.json')
        if receipt.get('input_sha256')!=unity_inputs():problems.append('Unity 코드 변경 후 재검사 필요')
        if receipt.get('passed') is not True:problems.append('Unity 검사 실패')
        for name in ('tube_same_mesh_verification.json','tissue_xpbd_material_verification.json','unity_python_agreement.json'):
            if read(name).get('passed') is not True:problems.append('수치 검사 실패: '+name)
        smoke=read('runtime_smoke_check.json')
        if not all(smoke.get(k) for k in ('initialized','physics_advanced','measured_PAP_loaded')):
            problems.append('Unity 실행 검사 미완료')
        paired=read('paired_inflation_validation.json')
        if paired.get('numerical_equilibrium_passed') is not True:problems.append('독립 실험 기준 모델 수치 평형 실패')
        population=read('population_profile.json')
        patient_agreement=read('patient_unity_agreement.json')
        exported=read('patient_runtime_export.json')
        if not validate_patient_agreement(patient_agreement,exported,TARGET/'Assets'/'StreamingAssets'/'Models'/'PatientRuntime.bytes'):
            problems.append('환자 Python–Unity 공통 모델 검증 불일치')
        reduced_model=read('patient_09_3d_reduced.json');reduced_agreement=read('patient_reduced_agreement.json')
        if not reduced_agreement_valid(reduced_agreement,reduced_model,TARGET/'Assets'/'StreamingAssets'/'Models'/'PatientReduced.bytes'):
            problems.append('3D 고속 환자 경로 검증 불일치')
        nonlinear_path=TARGET/'Assets'/'StreamingAssets'/'Models'/'PatientNonlinear.bytes'
        if nonlinear_path.exists():
            from .nonlinear_reduced import physics_recipe_digest
            nl_export=read('patient_nonlinear_export.json');nl_agreement=read('patient_nonlinear_agreement.json')
            nl_dynamic=read('patient_09_nonlinear_transient.json');nl_static=read('patient_09_nonlinear_enriched.json')
            value=nl_agreement.get('relative_trace_error')
            if not (nl_dynamic.get('passed') is True and nl_static.get('all_full_force_residuals_pass') is True
                and nl_agreement.get('passed') is True and isinstance(value,(int,float)) and math.isfinite(value) and 0<=value<=1e-8
                and nl_agreement.get('problem_sha256')==nl_export.get('problem_sha256') and sha(nonlinear_path)==nl_export.get('binary_sha256')):
                problems.append('비선형 환자 경로 검증 불일치')
            model_path=OUT/'patient_09_nonlinear_enriched_model.npz'
            if not model_path.exists() or not (nl_export.get('model_sha256')==nl_static.get('model_sha256')==nl_dynamic.get('model_sha256')==sha(model_path)):
                problems.append('비선형 모델 변경 후 FEM 재검증 필요')
            if not (nl_export.get('physics_recipe_sha256')==nl_static.get('physics_recipe_sha256')==nl_dynamic.get('physics_recipe_sha256')==physics_recipe_digest()):
                problems.append('비선형 물리 코드 변경 후 FEM 재검증 필요')
        for deployed in sorted((TARGET/'Assets'/'StreamingAssets'/'Models').glob('PatientNonlinear_*.bytes')):
            if deployed.name.endswith('.health.bytes'):continue
            pid=int(deployed.stem.rsplit('_',1)[1]);tag=f'patient_{pid:02d}'
            published=read(tag+'_nonlinear_export.json');agreement=read(tag+'_nonlinear_agreement.json')
            static=read(tag+'_nonlinear_enriched.json');dynamic=read(tag+'_nonlinear_transient.json')
            from .reference_provenance import reference_current
            if not reference_current(dynamic):problems.append(f'사례 {pid}의 FEM/GPU 기준 계산 코드 변경 후 재검증 필요')
            if dynamic.get('error_metric')=='certified_upper_bound':
                from .certify_enriched_candidate import certificate_current
                if not certificate_current(dynamic):problems.append(f'사례 {pid}의 전체 궤적 오차 상한 증명 재검사 필요')
            health=deployed.with_suffix('.health.bytes');model=OUT/(tag+'_nonlinear_enriched_model.npz')
            value=agreement.get('relative_trace_error')
            valid=bool(published.get('passed') is True and static.get('passed') is True and static.get('all_full_force_residuals_pass') is True
                and dynamic.get('passed') is True and agreement.get('passed') is True and agreement.get('bounds_rejected') is True and agreement.get('surface_subset_equal') is True
                and isinstance(value,(int,float)) and math.isfinite(value) and 0<=value<=1e-8
                and agreement.get('problem_sha256')==published.get('problem_sha256') and sha(deployed)==published.get('binary_sha256')
                and health.exists() and sha(health)==published.get('health_binary_sha256') and model.exists()
                and published.get('model_sha256')==static.get('model_sha256')==dynamic.get('model_sha256')==sha(model)
                and published.get('physics_recipe_sha256')==static.get('physics_recipe_sha256')==dynamic.get('physics_recipe_sha256')==physics_recipe_digest())
            if not valid:problems.append(f'배포된 사례 {pid}의 비선형 검증 또는 형상 계측 근거 불일치')
        if population.get('cohort_n')!=60 or population.get('available_n')!=60:problems.append('전체 형상 집계 불완전')
        try:
            rendering=read('runtime_render_performance.json')
            render_current=bool(rendering.get('render_capture_nonblank') and rendering.get('numerical_finite')
                and rendering.get('input_sha256')==unity_inputs())
        except (OSError,ValueError):pass
    except (OSError,ValueError,KeyError) as error:
        problems.append('검사 근거 불완전: '+str(error))
    try:
        matched=read('matched_problem_audit.json')
        if matched.get('passed') is not True:problems.append('환자 공통 조건 검사 미통과')
    except (OSError,ValueError,KeyError):
        matched={};problems.append('환자 공통 조건 검사 근거 없음')
    try:
        performance=read('patient_reduced_render.json')
        fast_current=bool(performance.get('passed') and performance.get('input_sha256')==unity_inputs())
    except (OSError,ValueError,KeyError):fast_current=False
    result={'verified_workflow_current':not problems,'problems':problems,
        'primary_objective':'FEM accuracy versus runtime for pulmonary artery interaction',
        'matched_patient_problem_verified':matched.get('passed',False),
        'biological_pulsation_required_for_current_scope':False,
        'runtime_physics_backend':'CPU_reduced_nonlinear_StVK' if (TARGET/'Assets'/'StreamingAssets'/'Models'/'PatientNonlinear.bytes').exists() else 'CPU_reduced_linear',
        'runtime_solver_family':'reduced_global_implicit_FEM_equivalent_KKT',
        'standard_local_XPBD_speed_advantage_verified':False,
        'GPU_full_operator_probe_is_not_runtime_backend':True,
        'active_project':str(TARGET),'scope':'3D_pressure_only_reduced_linear_and_StVK_FEM_KKT_checks_not_clinical_validation',
        'patient_prestress_equivalence':False,'patient_3d_HGO':False,
        'paired_pressure_wall_motion_validation':False,'render_loop_measured_for_current_tube':render_current,
        'interactive_latency_measured':False,
        'automated_pressure_command_to_mesh_latency_measured':fast_current,
        'patient_render_performance_verified':fast_current,
        'journal_acceptance_or_readiness_percent':None}
    extended_path=OUT.parent/'10_extended_verification'/'extended_campaign_progress.json'
    extended_final=OUT.parent/'10_extended_verification'/'extended_finalization.json'
    if extended_path.exists():
        try:
            progress=json.loads(extended_path.read_text(encoding='utf-8'))
            result['extended_verification']={'state':progress.get('state'),'active_stage':progress.get('active_stage'),
                'scope':'historical_P1_reference_campaign; current_P2_evidence_is_reported_separately',
                'all_execution_complete':progress.get('all_execution_complete',False),'all_scientific_targets_met':progress.get('all_scientific_targets_met',False)}
            if extended_final.exists():
                proof=json.loads(extended_final.read_text(encoding='utf-8'))
                result['extended_verification']['historical_P1_gaps']=proof.get('gaps',[])
        except (OSError,ValueError):result['extended_verification']={'state':'status_file_unavailable'}
    from .rebuild_evidence import summary as rebuild_summary
    result['new_reference_verification']=rebuild_summary(OUT.parent/'11_convergence_rebuild')
    OUT.mkdir(parents=True,exist_ok=True)
    (OUT/'current_status.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    return result


def run(module,*arguments):
    subprocess.run([sys.executable,'-m',module,*arguments],cwd=CODE,check=True)


def editor_path():
    # Allow other machines to supply their installed editor, no silent fallback.
    editor=Path(os.environ.get('PULSE_UNITY_EDITOR',r'C:\Program Files\Unity\Hub\Editor\6000.2.6f2\Editor\Unity.exe'))
    if not editor.is_file():raise FileNotFoundError('Unity 편집기 경로를 PULSE_UNITY_EDITOR로 지정하세요')
    return editor


def benchmark_render():
    previous=OUT/'runtime_render_performance.json'
    if previous.exists():
        stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
        shutil.copy2(previous,OUT/f'runtime_render_history_{stamp}.json')
    subprocess.run([str(editor_path()),'-batchmode','-nographics','-quit','-projectPath',str(TARGET),
        '-executeMethod','BuildResearchPlayer.Run','-logFile',str(OUT/'player_build.log')],check=True)
    startup=None
    if os.name=='nt':
        startup=subprocess.STARTUPINFO();startup.dwFlags|=subprocess.STARTF_USESHOWWINDOW;startup.wShowWindow=4
    subprocess.run([str(TARGET/'Build'/'PulmonaryResearch.exe'),'--benchmark-output',str(OUT),
        '-screen-width','1280','-screen-height','720','-screen-fullscreen','0',
        '-logFile',str(OUT/'player_runtime.log')],check=True,timeout=120,startupinfo=startup)
    result=read('runtime_render_performance.json')
    result['window_requested_hidden']=False
    result['interactive_latency_measured']=False
    result['short_exploratory_benchmark_not_full_patient_performance_study']=True
    result['input_sha256']=unity_inputs()
    (OUT/'runtime_render_performance.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({k:v for k,v in result.items() if k!='input_sha256'},ensure_ascii=False,indent=2))


def compile_unity():
    receipt=OUT/'unity_build_receipt.json'
    receipt.write_text(json.dumps({'passed':False,'state':'running'}),encoding='utf-8')
    reports=['unity_python_agreement.json','runtime_smoke_check.json','patient_unity_agreement.json','patient_reduced_agreement.json']
    if (SOURCE/'Models'/'PatientNonlinear.bytes').exists():reports.append('patient_nonlinear_agreement.json')
    reports.extend(f'patient_{int(p.stem.rsplit("_",1)[1]):02d}_nonlinear_agreement.json'
        for p in sorted((SOURCE/'Models').glob('PatientNonlinear_*.bytes')) if not p.name.endswith('.health.bytes'))
    quality=SOURCE/'Models'/'TemporalQualityFixture.json'
    if quality.exists():
        for case in json.loads(quality.read_text(encoding='utf-8'))['cases']:
            reports.append(f"patient_{case['patient_id']:02d}_time{case['frequency_hz']}_agreement.json")
    for name in reports:
        # Remove only generated check files, so a failed editor cannot reuse old success.
        (TARGET/name).unlink(missing_ok=True)
    creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0)
    subprocess.run([str(editor_path()),'-batchmode','-nographics','-quit','-projectPath',str(TARGET),
        '-executeMethod','PrepareStandalone.Run','-logFile',str(OUT/'standalone_compile.log')],
        check=True,creationflags=creationflags)
    for name in reports:
        content=json.loads((TARGET/name).read_text(encoding='utf-8'))
        if name.startswith('unity') and content.get('passed') is not True:raise RuntimeError('Unity numerical comparison failed')
        if name.startswith('patient') and content.get('passed') is not True:raise RuntimeError('Patient Unity comparison failed')
        if name.startswith('runtime') and not all(content.get(k) for k in ('initialized','physics_advanced','measured_PAP_loaded')):
            raise RuntimeError('Unity runtime smoke check failed')
        shutil.copy2(TARGET/name,OUT/name)
    # Compile every original patient-viewer script too, in its matching dependency project.
    legacy=CODE/'.unity_verified_check'
    for folder,pattern in (('Scripts','*.cs'),('Models','*.json')):
        for path in (SOURCE/folder).glob(pattern):shutil.copy2(path,legacy/'Assets'/folder/path.name)
    shutil.copy2(SOURCE/'Editor'/'VerifiedUpgradeCheck.cs',legacy/'Assets'/'Editor'/'VerifiedUpgradeCheck.cs')
    subprocess.run([str(editor_path()),'-batchmode','-nographics','-quit','-projectPath',str(legacy),
        '-executeMethod','VerifiedUpgradeCheck.Run','-logFile',str(OUT/'unity_compile_check.log')],
        check=True,creationflags=creationflags)
    receipt.write_text(json.dumps({'passed':True,'completed_utc':datetime.now(timezone.utc).isoformat(),
        'input_sha256':unity_inputs(),'original_patient_scripts_compiled':True,
        'includes_visual_review':False},ensure_ascii=False,indent=2),encoding='utf-8')
    pipeline=read('pipeline_status.json')
    pipeline['state']='passed_supported_verification_scope'
    pipeline['unity_compilation_required_after_script_changes']=False
    (OUT/'pipeline_status.json').write_text(json.dumps(pipeline,ensure_ascii=False,indent=2),encoding='utf-8')


def patient_render():
    subprocess.run([str(editor_path()),'-batchmode','-nographics','-quit','-projectPath',str(TARGET),
        '-executeMethod','BuildResearchPlayer.Run','-logFile',str(OUT/'patient_reduced_build.log')],check=True)
    path=OUT/'patient_reduced_render.json';path.unlink(missing_ok=True)
    startup=None
    if os.name=='nt':
        startup=subprocess.STARTUPINFO();startup.dwFlags|=subprocess.STARTF_USESHOWWINDOW;startup.wShowWindow=0
    subprocess.run([str(TARGET/'Build'/'PulmonaryResearch.exe'),'--patient-reduced-smoke',str(OUT),
        '-screen-width','1280','-screen-height','720','-screen-fullscreen','0','-logFile',str(OUT/'patient_reduced_player.log')],
        check=True,timeout=120,startupinfo=startup)
    result=read(path.name);result['input_sha256']=unity_inputs()
    result['short_single_case_benchmark_not_full_cohort_FPS']=True
    result['window_hidden']=True
    result['physical_mouse_to_screen_latency_measured']=False
    path.write_text(json.dumps(result,indent=2),encoding='utf-8')
    if not result.get('passed'):raise RuntimeError('Patient runtime performance gate failed')


def main():
    parser=argparse.ArgumentParser(description='폐동맥 연구 프로젝트 통합 실행')
    parser.add_argument('action',choices=('verify','status','open','render','accuracy','upgrade3d','patient-render','gpu-probe','campaign','long-profile','envelope','extended','convergence','probe-step'),nargs='?',default='status')
    args=parser.parse_args()
    if args.action=='probe-step':
        run('src.p2_step_probe');return 0
    if args.action=='convergence':
        from .campaign_lock import exclusive_campaign
        try:
            with exclusive_campaign(OUT.parent/'10_extended_verification'/'extended_campaign.lock'):pass
        except RuntimeError:
            print('검증 계산이 이미 실행 중입니다. 중복 실행하지 않고 현재 상태를 표시합니다.')
            print(json.dumps(check_status(),ensure_ascii=False,indent=2));return 0
        run('src.convergence_rebuild_campaign')
        progress=json.loads((OUT.parent/'11_convergence_rebuild'/'stepwise_progress.json').read_text(encoding='utf-8'))
        return 0 if progress.get('all_numerical_stages_passed') is True else 1
    if args.action=='extended':run('src.extended_campaign');return 0
    if args.action=='campaign':
        run('src.validation_campaign');run('src.finalize_multishape');return 0
    if args.action=='long-profile':run('src.patient_runtime_profile','--build');return 0
    if args.action=='envelope':run('src.operating_envelope_audit');return 0
    if args.action=='gpu-probe':run('src.gpu_driver_probe','--full-3d');return 0
    if args.action=='upgrade3d':
        run('src.upgrade_patient_3d','--patient','9','--rank','8','--export')
        run('src.upgrade_patient_3d','--patient','42','--rank','8')
        run('src.reduced_time_audit');run('src.patient_nonlinear_audit')
        run('src.patient_nonlinear_reference');run('src.enrich_nonlinear');run('src.nonlinear_transient_audit')
        run('src.export_nonlinear_runtime')
        run('src.cohort_reduced_audit','--resume');run('src.run_verified_upgrade')
        compile_unity();patient_render();run('src.write_upgrade_review')
        return 0 if check_status()['verified_workflow_current'] else 1
    if args.action=='patient-render':patient_render();return 0
    if args.action=='accuracy':
        run('src.patient_projector_benchmark')
        profile=read('population_profile.json')
        for patient in sorted(set(profile['development_stratum_medoids'].values())):
            run('src.patient_static_verification','--patient',str(patient))
        run('src.matched_problem_audit')
        run('src.write_upgrade_review')
        print(json.dumps(check_status(),ensure_ascii=False,indent=2));return 0
    if args.action=='render':
        benchmark_render();return 0
    if args.action=='open':
        state=check_status()
        if not state['verified_workflow_current']:
            print('현재 파일의 검증이 완료되지 않았습니다. 먼저 통합 검사(verify)를 실행하세요.')
            print(json.dumps(state,ensure_ascii=False,indent=2));return 1
        subprocess.Popen([str(editor_path()),'-projectPath',str(TARGET)])
        return 0
    if args.action=='verify':
        run('src.run_verified_upgrade')
        profile=read('population_profile.json')
        representatives=sorted(set(profile['development_stratum_medoids'].values()))
        for patient in representatives:run('src.audit_patient_reference','--patient',str(patient))
        run('src.pressure_reference_audit')
        run('src.population_error_audit')
        run('src.geometry_load_audit')
        run('src.patient_projector_benchmark')
        for patient in representatives:run('src.patient_static_verification','--patient',str(patient))
        run('src.matched_problem_audit')
        run('src.audit_patient_reference','--patient',str(profile['representative_patient_id']),'--element','wedge')
        compile_unity()
        pipeline=read('pipeline_status.json')
        pipeline['state']='passed_supported_verification_scope'
        pipeline['unity_compilation_required_after_script_changes']=False
        (OUT/'pipeline_status.json').write_text(json.dumps(pipeline,ensure_ascii=False,indent=2),encoding='utf-8')
        run('src.write_upgrade_review')
    result=check_status()
    print(json.dumps(result,ensure_ascii=False,indent=2))
    return 0 if result['verified_workflow_current'] else 1


if __name__=='__main__':raise SystemExit(main())
