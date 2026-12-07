"""All 60 cases: short dynamic probes, not long-transient or clinical validation."""
from pathlib import Path
import gc,json,time,argparse
import numpy as np
import yaml
from .project_paths import dataset_root
from .vtk_loader import build_xpbd_mesh
from .patient_reduced import PROBLEM_3D,prepare_reduction,modal_step,retention
from .geometry_load_audit import boundary_quality


def algorithm_digest():
    import hashlib,inspect
    return hashlib.sha256((''.join(inspect.getsource(f) for f in (prepare_reduction,modal_step,retention))+
        repr((0.,.25,1.,.5,0.,1.,0.,.75,1.,0.,.25,0.))).encode()).hexdigest()


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--resume',action='store_true');args=parser.parse_args()
    code=Path(__file__).resolve().parents[1];out=code.parent/'03_분석결과'/'09_verified_upgrade'
    data=dataset_root(code/'config.yaml',yaml.safe_load((code/'config.yaml').read_text(encoding='utf-8')))
    cases=[];path=out/'cohort_3d_reduced_audit.json'
    if args.resume and path.exists():
        saved=json.loads(path.read_text(encoding='utf-8'))
        if saved.get('probe_implementation_sha256')!=algorithm_digest():raise RuntimeError('Cached cohort algorithm changed; rerun without --resume')
        # Rebuild actual problem contracts before reusing a checkpoint; do not
        # select cached cases by error or silently reuse another model.
        for case in saved['cases']:
            mesh=build_xpbd_mesh(data,case['patient_id']);system,force,contract=PROBLEM_3D.build(mesh)
            if case.get('problem_sha256')!=contract['problem_sha256']:raise RuntimeError('Cached cohort conditions changed')
            cases.append(case);del mesh,system,force;gc.collect()
        print(f'Resuming after {len(cases)} completed cases',flush=True)
    completed={c['patient_id'] for c in cases}
    for patient in range(1,61):
        if patient in completed:continue
        started=time.perf_counter()
        try:
            mesh=build_xpbd_mesh(data,patient);system,force,contract=PROBLEM_3D.build(mesh)
            model=prepare_reduction(system,force,rank=8);dt=model['dt']
            u=np.zeros(len(model['free']));v=u.copy();q=np.zeros(len(model['values']));mv=q.copy();err=0.;ref=0.;peak=0.;maximum=0.
            for scale in (0.,.25,1.,.5,0.,1.,0.,.75,1.,0.,.25,0.):
                old=u;u=model['factor'].solve(model['mass']/dt**2*(u+retention(dt)*dt*v)+model['force']*scale);v=(u-old)/dt
                q,mv=modal_step(q,mv,scale,model);difference=np.linalg.norm(model['shapes']@q-u);norm=np.linalg.norm(u)
                err+=difference**2;ref+=norm**2;peak=max(peak,difference);maximum=max(maximum,norm)
            relative=float(np.sqrt(err/max(ref,1e-30)));worst=float(peak/max(maximum,1e-30))
            item={'patient_id':patient,'relative_trajectory_l2':relative,'peak_error_over_peak_reference':worst,
                  'numerical_passed':relative<=.01 and worst<=.01,'steps':12,'full_xyz_free_except_ends':True,
                  'boundary_quality':boundary_quality(mesh.pressure_triangles,mesh.fixed_mask),
                  'seconds':time.perf_counter()-started,'problem_sha256':contract['problem_sha256']}
            del model,system,mesh;gc.collect()
        except Exception as error:
            item={'patient_id':patient,'numerical_passed':False,'error':repr(error),'seconds':time.perf_counter()-started}
        cases.append(item);print(json.dumps(item),flush=True)
        values=[c['relative_trajectory_l2'] for c in cases if 'relative_trajectory_l2' in c]
        report={'cohort_n':60,'completed_n':len(cases),'cases':cases,'excluded_ids':[],
                'probe_implementation_sha256':algorithm_digest(),
                'numerical_passed_n':sum(c['numerical_passed'] for c in cases),
                'mean_relative_trajectory_l2_completed_cases':float(np.mean(values)) if values else None,
                'maximum_relative_trajectory_l2_completed_cases':max(values) if values else None,
                'scope':'12_short_dynamic_probes_per_case_not_long_transient_or_clinical_validation',
                'all_complete':len(cases)==60,'all_numerical_passed':len(cases)==60 and all(c['numerical_passed'] for c in cases)}
        path.write_text(json.dumps(report,indent=2),encoding='utf-8')
    if not report['all_numerical_passed']:raise SystemExit(1)


if __name__=='__main__':main()
