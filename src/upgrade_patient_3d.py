"""Build, test, and export pressure-only 3D reduced XPBD; contact is deferred."""
from pathlib import Path
from time import perf_counter
import argparse,json,struct
import numpy as np
import yaml
from .project_paths import dataset_root
from .vtk_loader import build_xpbd_mesh,_oriented_boundary_faces
from .patient_reduced import PROBLEM_3D,DAMPING_RATE,prepare_reduction,verify_transient,modal_step,retention
from .patient_reduced import recipe_digest


def main():
    recipe_at_start=recipe_digest()
    code=Path(__file__).resolve().parents[1];root=code.parent;out=root/'03_분석결과'/'09_verified_upgrade'
    parser=argparse.ArgumentParser();parser.add_argument('--patient',type=int,default=9)
    parser.add_argument('--rank',type=int,default=24);parser.add_argument('--export',action='store_true')
    args=parser.parse_args();data=dataset_root(code/'config.yaml',yaml.safe_load((code/'config.yaml').read_text(encoding='utf-8')))
    mesh=build_xpbd_mesh(data,args.patient);system,force,contract=PROBLEM_3D.build(mesh)
    print(f'Preparing 3D patient {args.patient}: {system.free.sum()} free DOFs',flush=True)
    model=prepare_reduction(system,force,args.rank)
    print(f'Basis ready: {len(model["values"])} modes, {model["preparation_seconds"]:.2f}s',flush=True)
    checks=[]
    for kind in ('smooth','ramp','release','filtered_release'):
        result=verify_transient(model,kind);checks.append(result);print(json.dumps(result),flush=True)
    # Temporal refinement estimate on the SAME reduced spatial basis. It is not
    # a fine-step full FEM test, and is reported separately from spatial error.
    q=np.zeros(len(model['values']));v=q.copy();fine=q.copy();fv=q.copy();d=PROBLEM_3D.dt_seconds
    from .patient_reduced import pressure_protocol
    terr=0.;tnorm=0.
    for step in range(1,241):
        q,v=modal_step(q,v,pressure_protocol(step*d,'smooth'),model)
        for sub in range(2):fine,fv=modal_step(fine,fv,pressure_protocol(((step-1)*2+sub+1)*d/2,'smooth'),model,dt=d/2)
        delta=model['shapes']@(q-fine);reference=model['shapes']@fine
        terr+=delta@delta;tnorm+=reference@reference
    dt_error=float(np.sqrt(terr/max(tnorm,1e-30)))
    passed=all(c['trajectory_relative_l2']<=.01 and c['peak_error_over_peak_reference']<=.01 for c in checks)
    report={'patient_id':args.patient,'problem_contract':contract,'model_recipe_sha256':recipe_at_start,'nodes':len(mesh.rest_points_m),
            'free_dofs':int(system.free.sum()),'all_nodes_Z_fixed':False,'rank':len(model['values']),
            'damping_rate_per_second':DAMPING_RATE,'damping_source':'artificial_engineering_setting_not_tissue_measurement',
            'retention_per_step':float(retention(d)),'preparation_seconds':model['preparation_seconds'],
            'spatial_reduction_checks':checks,'reduced_dt_halving_relative_l2':dt_error,
            'dt_halving_is_full_FEM_test':False,'spatial_design_target':.01,'passed':passed,
            'clinical_validation':False,'nonlinear_runtime':False,'contact_implemented':False}
    if args.export and passed:
        fullshapes=np.zeros((system.rest.size,len(model['values'])));fullshapes[model['free']]=model['shapes']
        faces=_oriented_boundary_faces(mesh.rest_points_m,mesh.tets)
        q=np.zeros(len(model['values']));v=q.copy();trace=[]
        for step in range(1,241):
            q,v=modal_step(q,v,pressure_protocol(step*d,'filtered_release'),model);trace.append(q.copy())
        path=root/'PulseOrganSim'/'Assets'/'Models'/'PatientReduced.bytes'
        with path.open('wb') as f:
            f.write(struct.pack('<5i2d',20261027,args.patient,len(mesh.rest_points_m),len(model['values']),faces.size,d,DAMPING_RATE))
            f.write(contract['problem_sha256'].encode('ascii'))
            for array,dtype in ((mesh.rest_points_m,'<f8'),(faces,'<i4'),(model['values'],'<f8'),(model['modal_force'],'<f8'),(fullshapes,'<f8'),(np.asarray(trace),'<f8')):
                f.write(np.asarray(array,dtype=dtype).tobytes())
        report['exported_binary']=str(path)
        import hashlib
        report['binary_sha256']=hashlib.sha256(path.read_bytes()).hexdigest()
    (out/f'patient_{args.patient:02d}_3d_reduced.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    np.savez_compressed(out/f'patient_{args.patient:02d}_3d_basis.npz',shapes=model['shapes'],values=model['values'],modal_force=model['modal_force'],free=model['free'],rest=mesh.rest_points_m)
    if not passed:raise SystemExit('Reduction exceeds spatial error budget; no export')


if __name__=='__main__':main()
