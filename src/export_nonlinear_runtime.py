"""Export only after independent full-space static and transient error gates."""
from pathlib import Path
import hashlib,json,struct,argparse,shutil
import numpy as np
import yaml
from .patient_reduced import PROBLEM_3D,DAMPING_RATE,pressure_protocol
from .nonlinear_reduced import step,physics_recipe_digest
from .project_paths import dataset_root
from .vtk_loader import build_xpbd_mesh,_oriented_boundary_faces


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--patient',type=int,default=9);args=parser.parse_args();tag=f'patient_{args.patient:02d}'
    code=Path(__file__).resolve().parents[1];root=code.parent;out=root/'03_분석결과'/'09_verified_upgrade'
    static=json.loads((out/f'{tag}_nonlinear_enriched.json').read_text(encoding='utf-8'))
    dynamic=json.loads((out/f'{tag}_nonlinear_transient.json').read_text(encoding='utf-8'))
    if not static['passed'] or not static['all_full_force_residuals_pass'] or not dynamic['passed']:
        raise RuntimeError('Nonlinear runtime activation rejected by full-space error gates')
    if dynamic.get('error_metric')=='certified_upper_bound':
        from .certify_enriched_candidate import certificate_current
        if not certificate_current(dynamic):raise RuntimeError('Stale or invalid trajectory error certificate')
    from .reference_provenance import reference_current
    if not reference_current(dynamic):raise RuntimeError('Extended FEM/GPU reference implementation changed after verification')
    model_sha=hashlib.sha256((out/f'{tag}_nonlinear_enriched_model.npz').read_bytes()).hexdigest()
    if static.get('model_sha256')!=model_sha or dynamic.get('model_sha256')!=model_sha:
        raise RuntimeError('Nonlinear model changed after FEM verification; rerun the checks')
    if static.get('physics_recipe_sha256')!=physics_recipe_digest() or dynamic.get('physics_recipe_sha256')!=physics_recipe_digest():
        raise RuntimeError('Nonlinear physics code changed after FEM verification')
    data=dataset_root(code/'config.yaml',yaml.safe_load((code/'config.yaml').read_text(encoding='utf-8')))
    mesh=build_xpbd_mesh(data,args.patient);saved=np.load(out/f'{tag}_nonlinear_enriched_model.npz')
    model={name:saved[name] for name in ('k','cubic','quartic','f0','f1','f2')};shapes=saved['shapes'];rank=shapes.shape[1]
    q=np.zeros(rank);v=q.copy();trace=[];dt=PROBLEM_3D.dt_seconds
    for index in range(1,241):q,v,_=step(q,v,pressure_protocol(index*dt,'filtered_release'),model,dt,DAMPING_RATE);trace.append(q.copy())
    metadata={'constitutive':'StVK','pressure':'current_area_follower','boundary':'end_xyz_fixed','initial_stress':'zero',
              'young_pa':PROBLEM_3D.young_pa,'poisson':PROBLEM_3D.poisson,'density_kg_m3':PROBLEM_3D.density_kg_m3,'dt_seconds':dt,'damping_rate_per_second':DAMPING_RATE,
              'pressure_range_mmhg':[0,10],'pressure_transition_seconds':.2,'training_pressures_mmhg':static['training_pressures_mmhg']}
    digest=hashlib.sha256(json.dumps(metadata,sort_keys=True).encode()+mesh.rest_points_m.tobytes()+shapes.tobytes()).hexdigest()
    path=root/'PulseOrganSim'/'Assets'/'Models'/f'PatientNonlinear_{args.patient:02d}.bytes';faces=_oriented_boundary_faces(mesh.rest_points_m,mesh.tets)
    with path.open('wb') as f:
        f.write(struct.pack('<5i2d',20261028,args.patient,len(mesh.rest_points_m),rank,faces.size,dt,DAMPING_RATE));f.write(digest.encode('ascii'))
        for array,dtype in ((mesh.rest_points_m,'<f8'),(faces,'<i4'),(shapes,'<f8'),*[(model[name],'<f8') for name in ('k','cubic','quartic','f0','f1','f2')],(np.asarray(trace),'<f8')):
            f.write(np.asarray(array,dtype=dtype).tobytes())
    health=path.with_suffix('.health.bytes')
    fixture_step=120
    displacement=(shapes@np.asarray(trace)[fixture_step-1]).reshape(-1,3)
    du=np.stack([displacement[mesh.tets[:,i]]-displacement[mesh.tets[:,0]] for i in (1,2,3)],axis=2)
    expected_min_j=float(np.linalg.det(np.eye(3)+du@mesh.dm_inverse).min())
    with health.open('wb') as f:
        f.write(struct.pack('<3i',20261030,len(mesh.rest_points_m),len(mesh.tets)));f.write(digest.encode('ascii'))
        f.write(np.asarray(mesh.tets,dtype='<i4').tobytes());f.write(np.asarray(mesh.dm_inverse,dtype='<f8').tobytes())
        f.write(struct.pack('<id',fixture_step,expected_min_j))
    report={'passed':True,'problem_sha256':digest,'model_sha256':model_sha,'physics_recipe_sha256':physics_recipe_digest(),'binary_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),
            'health_binary_sha256':hashlib.sha256(health.read_bytes()).hexdigest(),
            'patient_id':args.patient,'rank':rank,'physics':metadata,'source':'matched_FEM_training_and_load_checks_not_clinical_fit',
            'dynamic_error_metric':dynamic.get('error_metric','exact_trajectory_comparison'),
            'clinical_validation':False,'contact_implemented':False}
    (out/f'{tag}_nonlinear_export.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    if args.patient==9:
        shutil.copy2(path,path.with_name('PatientNonlinear.bytes'));shutil.copy2(health,path.with_name('PatientNonlinear.health.bytes'))
        (out/'patient_nonlinear_export.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(report,indent=2))


if __name__=='__main__':main()
