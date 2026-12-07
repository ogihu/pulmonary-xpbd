"""Geometry-selected multi-anatomy campaign; retain failed and unattempted cases."""
from pathlib import Path
from datetime import datetime,timezone
import argparse,json,subprocess,sys,hashlib
from .patient_reduced import recipe_digest
from .nonlinear_reduced import physics_recipe_digest


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--patients',default='9,42,52,15');parser.add_argument('--force',action='store_true');args=parser.parse_args()
    code=Path(__file__).resolve().parents[1];out=code.parent/'03_분석결과'/'09_verified_upgrade'
    ids=[int(p) for p in args.patients.split(',')]
    if len(ids)!=len(set(ids)) or any(p<1 or p>60 for p in ids):raise ValueError('Invalid cases')
    roles={9:'development_pediatric_geometry_medoid',42:'adult_geometry_medoid',52:'minimum_surface_area',15:'maximum_surface_area_static_and_runtime_burden_case'}
    path=out/'multi_anatomy_campaign.json'
    if path.exists():
        stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
        (out/f'multi_anatomy_campaign_history_{stamp}.json').write_bytes(path.read_bytes())
    plan={'started_utc':datetime.now(timezone.utc).isoformat(),'selected_by_solver_error':False,
          'planned_ids':ids,'roles':roles,'cases':[],
          'training_pressures_mmhg':[2.5,5.,10.],'check_pressures_mmhg':[1.,3.5,7.5,8.75],
          'outside_runtime_range_pressures_mmhg':[12.5,15.,20.],
          'clinical_validation':False,'case_15_full_dynamic_comparison_planned':False,
          'full_dynamic_protocol':'240 steps, 1s filtered_release, except maximum-size static burden case'}
    def save():path.write_text(json.dumps(plan,indent=2),encoding='utf-8')
    def run(module,*extra):return subprocess.run([sys.executable,'-m',module,*extra],cwd=code).returncode
    save()
    for patient in ids:
        record={'patient_id':patient,'role':roles.get(patient,'explicit_requested_case'),'stages':[],'completed':False};plan['cases'].append(record);save()
        linear=out/f'patient_{patient:02d}_3d_reduced.json'
        cached=json.loads(linear.read_text(encoding='utf-8')) if linear.exists() else {}
        stages=[]
        if not cached.get('passed') or cached.get('model_recipe_sha256')!=recipe_digest():
            stages.append(('src.upgrade_patient_3d',['--patient',str(patient),'--rank','8']))
        stages.extend([('src.patient_nonlinear_reference',['--patient',str(patient)]),('src.enrich_nonlinear',['--patient',str(patient)])])
        if patient!=15:
            stages.extend([('src.nonlinear_transient_audit',['--patient',str(patient)]),('src.export_nonlinear_runtime',['--patient',str(patient)])])
        for module,extra in stages:
            cache_names={'src.patient_nonlinear_reference':'nonlinear_full_reference','src.enrich_nonlinear':'nonlinear_enriched',
                         'src.nonlinear_transient_audit':'nonlinear_transient'}
            if not args.force and module in cache_names:
                cached_path=out/f'patient_{patient:02d}_{cache_names[module]}.json'
                previous=json.loads(cached_path.read_text(encoding='utf-8')) if cached_path.exists() else {}
                fresh=previous.get('physics_recipe_sha256')==physics_recipe_digest()
                if module!='src.patient_nonlinear_reference':
                    model=out/f'patient_{patient:02d}_nonlinear_enriched_model.npz'
                    fresh=fresh and model.exists() and previous.get('model_sha256')==hashlib.sha256(model.read_bytes()).hexdigest()
                if module=='src.patient_nonlinear_reference':fresh=fresh and previous.get('requested_pressures_mmhg')==[1.,2.5,3.5,5.,7.5,8.75,10.,12.5,15.,20.]
                if fresh and (previous.get('passed') is True or module=='src.enrich_nonlinear'):
                    record['stages'].append({'module':module,'returncode':0,'reused_current_evidence':True});save();continue
            rc=run(module,*extra);record['stages'].append({'module':module,'returncode':rc});save()
            if rc:record['failure_stage']=module;break
        record['completed']=True
        result=out/f'patient_{patient:02d}_nonlinear_enriched.json'
        enriched=json.loads(result.read_text(encoding='utf-8')) if result.exists() else {}
        record['static_passed']=bool(enriched.get('physics_recipe_sha256')==physics_recipe_digest() and enriched.get('passed') and enriched.get('all_full_force_residuals_pass'))
        if patient!=15:
            result=out/f'patient_{patient:02d}_nonlinear_transient.json'
            transient=json.loads(result.read_text(encoding='utf-8')) if result.exists() else {}
            record['dynamic_passed']=bool(transient.get('physics_recipe_sha256')==physics_recipe_digest() and transient.get('passed'))
        save();print(json.dumps(record),flush=True)
    plan['all_planned_stages_complete']=True;save()


if __name__=='__main__':main()
