"""Current cross-shape evidence including failures; no readiness percentage."""
import json,hashlib
from pathlib import Path
from .project import OUT,SOURCE,TARGET,unity_inputs
from .nonlinear_reduced import physics_recipe_digest


def main():
    def read(name):
        p=OUT/name
        return json.loads(p.read_text(encoding='utf-8')) if p.exists() else {}
    campaign=read('multi_anatomy_campaign.json');rows=[]
    extended=read('../10_extended_verification/extended_campaign_progress.json')
    try:
        unity_receipt=read('unity_build_receipt.json')
        unity_code_current=unity_receipt.get('passed') is True and unity_receipt.get('input_sha256')==unity_inputs()
    except OSError:unity_code_current=False
    deployed_ids=[int(p.stem.rsplit('_',1)[1]) for p in (TARGET/'Assets'/'StreamingAssets'/'Models').glob('PatientNonlinear_*.bytes')
        if not p.name.endswith('.health.bytes') and p.stem.rsplit('_',1)[1].isdigit()]
    planned_ids=sorted(set(campaign.get('planned_ids',[]))|set(extended.get('plan',{}).get('patients',[]))|set(deployed_ids))
    for pid in planned_ids:
        tag=f'patient_{pid:02d}';static=read(tag+'_nonlinear_enriched.json');dynamic=read(tag+'_nonlinear_transient.json')
        model_path=OUT/(tag+'_nonlinear_enriched_model.npz')
        model_sha=hashlib.sha256(model_path.read_bytes()).hexdigest() if model_path.exists() else None
        current=bool(model_sha and static.get('physics_recipe_sha256')==physics_recipe_digest() and static.get('model_sha256')==model_sha)
        dynamic_current=bool(model_sha and dynamic.get('physics_recipe_sha256')==physics_recipe_digest() and dynamic.get('model_sha256')==model_sha)
        from .reference_provenance import reference_current
        dynamic_current=dynamic_current and reference_current(dynamic)
        if dynamic.get('error_metric')=='certified_upper_bound':
            from .certify_enriched_candidate import certificate_current
            dynamic_current=dynamic_current and certificate_current(dynamic)
        filename=f'PatientNonlinear_{pid:02d}.bytes';source=SOURCE/'Models'/filename;deployed=TARGET/'Assets'/'StreamingAssets'/'Models'/filename
        export=read(tag+'_nonlinear_export.json');agreement=read(tag+'_nonlinear_agreement.json')
        deployed_bytes_current=source.exists() and deployed.exists() and hashlib.sha256(source.read_bytes()).hexdigest()==hashlib.sha256(deployed.read_bytes()).hexdigest()==export.get('binary_sha256')
        parity_current=bool(current and dynamic_current and deployed_bytes_current and unity_code_current and agreement.get('passed') is True and agreement.get('surface_subset_equal') is True and agreement.get('problem_sha256')==export.get('problem_sha256'))
        row={'patient_id':pid,'current_static_available':current,'current_dynamic_available':dynamic_current,
             'planned_role':campaign.get('roles',{}).get(str(pid),'extended_repeat_validation'),
             'original_campaign_full_dynamic_planned':pid in campaign.get('planned_ids',[]) and pid!=15,
             'full_dynamic_comparison_planned':(pid in campaign.get('planned_ids',[]) and pid!=15) or pid in extended.get('plan',{}).get('patients',[]),
             'static_passed':current and static.get('passed') is True and static.get('all_full_force_residuals_pass') is True,
             'static_failures':[r for r in static.get('cases',[]) if r['full_force_residual']>.01 or r['relative_displacement_error_vs_full_nonlinear_FEM']>.01 or r['minimum_jacobian']<=0] if current else [],
             'exported_for_Unity':source.exists(),'deployed_bytes_current':deployed_bytes_current,'Unity_parity_current':parity_current,
             'published_to_Unity':parity_current}
        trial=next((r for r in campaign.get('cases',[]) if r['patient_id']==pid),{})
        row['original_trial_stage_failure']=trial.get('failure_stage')
        candidate=read(tag+'_nonlinear_candidate.json')
        if candidate:
            row['experimental_enrichment']={'rank':candidate.get('rank'),'static_gates_pass':candidate.get('static_gates_pass'),
                'initial_candidate_runtime_published':candidate.get('runtime_published'),'exact_full_dynamic_error_measured':candidate.get('full_dynamic_validated'),
                'current_exact_dynamic_comparison':dynamic_current and static.get('model_sha256')==candidate.get('model_sha256') and 'relative_trajectory_l2' in dynamic,
                'now_active_with_certified_bound':static.get('model_sha256')==candidate.get('model_sha256') and dynamic.get('error_metric')=='certified_upper_bound',
                'nontraining_pressure_checks':[r for r in candidate.get('cases',[]) if not r.get('training_snapshot')]}
        old=read(tag+'_baseline11_nonlinear_enriched.json')
        if old:row['archived_baseline_static_failures']=[r for r in old.get('cases',[]) if r['full_force_residual']>.01]
        if row['current_dynamic_available']:
            row['dynamic_passed']=dynamic.get('passed') is True
            for key in ('relative_trajectory_l2','peak_error_over_peak_reference','maximum_nodal_error_mm','steps','seconds','full_nonlinear_FEM_seconds','reduced_nonlinear_and_reconstruction_seconds','reason','failed_step'):
                if key in dynamic:row[key]=dynamic[key]
            for key in ('error_metric','relative_trajectory_l2_upper_bound','peak_error_over_peak_reference_upper_bound','maximum_nodal_error_mm_upper_bound'):
                if key in dynamic:row[key]=dynamic[key]
        repeated=read(f'../10_extended_verification/{tag}_cycles5_dt240_level0_gpu_gpu_amg.json')
        from .extended_evidence import repeated_reference_valid
        row['repeated_cycle_validation']={k:repeated.get(k) for k in ('state','cycles','steps','seconds','relative_trajectory_l2','peak_error_over_peak_reference','maximum_nodal_error_mm','cycles_report')}
        row['repeated_cycle_validation']['accepted_current_model']=bool(repeated_reference_valid(repeated,pid) and repeated.get('model_sha256')==model_sha)
        force=read(f'../10_extended_verification/{tag}_sampled_dynamic_force.json')
        from .fast_fem_solver import engine_digest
        row['sampled_dynamic_force_validation']={k:force.get(k) for k in ('sample_count','all_time_steps_checked','sampled_force_trajectory_relative_L2',
            'maximum_loaded_relative_force_residual','sampled_dynamic_force_gate_pass')}
        row['sampled_dynamic_force_validation']['accepted_current_model']=bool(force.get('sampled_dynamic_force_gate_pass')
            and force.get('model_sha256')==model_sha and force.get('reference_implementation_sha256')==engine_digest()
            and force.get('implementation_sha256')==hashlib.sha256((Path(__file__).parent/'dynamic_force_audit.py').read_bytes()).hexdigest())
        rows.append(row)
    long_runs=[]
    for path in sorted(OUT.glob('patient*_receipt.json')):
        receipt=read(path.name)
        if 'requested_actual_wall_seconds' not in receipt:continue
        report=read(path.name.replace('_receipt.json','.json'))
        long_runs.append({'receipt_file':path.name,'state':receipt.get('state'),'passed':receipt.get('passed',False),
            'requested_wall_seconds':receipt['requested_actual_wall_seconds'],'actual_report_seconds':report.get('duration_wall_seconds'),
            'condition':receipt.get('condition'),'result':report})
    tissue=read('external_PA_StVK_limits.json')
    result={'objective':'accuracy/runtime tradeoff of reduced 3D pulmonary-artery FEM-equivalent KKT implementation',
        'local_XPBD_speed_advantage_established':False,'clinical_validation':False,'journal_readiness_percent':None,
        'selection_by_favorable_error':False,'cases':rows,'runtime_runs':long_runs,
        'numerical_limits':{'displacement_relative':.01,'full_force_residual':.01},
        'external_tissue_diagnostic':tissue,'boundary_diagnostic':read('pressure_boundary_diagnosis.json'),
        'operating_envelope':read('nonlinear_operating_envelope.json'),
        'reduced_only_temporal_convergence':read('nonlinear_time_refinement.json'),
        'extended_verification_progress':extended,
        'extended_verification_results':read('../10_extended_verification/extended_finalization.json'),
        'full_FEM_time_refinement':read('../10_extended_verification/full_FEM_time_convergence.json'),
        'full_FEM_mesh_refinement':{g:read(f'../10_extended_verification/{g}_full_FEM_mesh_convergence.json') for g in ('patient52','tube')},
        'time_quality_candidates_not_deployed_as_default':read('../10_extended_verification/temporal_quality_candidates.json'),
        'reference_wall_timings_are_not_an_optimized_language_matched_FEM_algorithm_benchmark':True,
        'remaining_requirements':['multi_shape_nonlinear_error_and_residual_gates','long_wall_clock_performance_and_memory',
            'matched_human_pressure_wall_motion_material_data_for_any_patient_fidelity_claim',
            '3D_anisotropic_tissue_constitutive_validation_before_large_deformation_biological_claims'],
        'contact_deferred':True,'basis_checks_not_blind':True,'preprocessing_cost_excluded_from_runtime':True}
    (OUT/'multishape_validation_summary.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({'cases':rows,'runtime_runs':[{'receipt_file':r['receipt_file'],'state':r['state'],'passed':r['passed']} for r in long_runs]}),flush=True)


if __name__=='__main__':main()
