"""Audit extrapolation without changing the trained basis or runtime limits."""
from pathlib import Path
import argparse,hashlib,json
import numpy as np
import yaml
from .nonlinear_reduced import evaluate,full_energy_gradient,physics_recipe_digest
from .patient_reduced import PROBLEM_3D
from .project_paths import dataset_root
from .vtk_loader import build_xpbd_mesh,MMHG_TO_PA
from .xpbd_solver import _add_pressure_forces


def equilibrium(model,q,scale):
    for iteration in range(80):
        _,g,h,f,j=evaluate(q,model);residual=g-scale*f;norm=np.linalg.norm(residual)
        if norm<=1e-8*max(np.linalg.norm(scale*f),1e-30):return q,iteration
        direction=np.linalg.solve(h-scale*j,-residual);fraction=1.
        while fraction>=1e-7:
            candidate=q+fraction*direction;_,ng,_,nf,_=evaluate(candidate,model)
            if np.linalg.norm(ng-scale*nf)<norm:break
            fraction*=.5
        if fraction<1e-7:raise RuntimeError('Equilibrium line search failed')
        q=candidate
    raise RuntimeError('Equilibrium iteration limit')


def main():
    p=argparse.ArgumentParser();p.add_argument('--patients',default='9,42,52,15');a=p.parse_args()
    code=Path(__file__).resolve().parents[1];out=code.parent/'03_분석결과'/'09_verified_upgrade'
    root=dataset_root(code/'config.yaml',yaml.safe_load((code/'config.yaml').read_text(encoding='utf-8')))
    cases=[]
    for patient in map(int,a.patients.split(',')):
        tag=f'patient_{patient:02d}';info=out/f'{tag}_nonlinear_enriched.json'
        if not info.exists():cases.append({'patient_id':patient,'state':'not_yet_available'});continue
        meta=json.loads(info.read_text(encoding='utf-8'));path=out/f'{tag}_nonlinear_enriched_model.npz'
        if meta.get('physics_recipe_sha256')!=physics_recipe_digest() or meta.get('model_sha256')!=hashlib.sha256(path.read_bytes()).hexdigest():
            cases.append({'patient_id':patient,'state':'stale_model_rejected'});continue
        saved=np.load(path);model={k:saved[k] for k in ('k','cubic','quartic','f0','f1','f2')};shapes=saved['shapes'];free=saved['free']
        mesh=build_xpbd_mesh(root,patient);q=np.zeros(shapes.shape[1]);rows=[]
        reference=json.loads((out/f'{tag}_nonlinear_full_reference.json').read_text(encoding='utf-8'))
        for record in reference['cases']:
            pressure=record['pressure_mmhg'];row={'pressure_mmhg':pressure,'runtime_supported_pressure':pressure<=10,'full_FEM_converged':record['passed']}
            if not record['passed']:rows.append(row);break
            try:
                q,iterations=equilibrium(model,q,pressure/10);u=(shapes@q).reshape(-1,3);points=mesh.rest_points_m+u
                expected=np.load(out/f'{tag}_nonlinear_full_{pressure:g}mmhg.npz')['displacement']
                _,internal,jac=full_energy_gradient(mesh.rest_points_m,mesh.tets,points,PROBLEM_3D.young_pa,PROBLEM_3D.poisson)
                external=np.zeros_like(points);_add_pressure_forces(points,mesh.pressure_triangles,pressure*MMHG_TO_PA,-1.,external)
                error=float(np.linalg.norm(u-expected)/np.linalg.norm(expected));residual=float(np.linalg.norm((internal-external).ravel()[free])/np.linalg.norm(external.ravel()[free]))
                row.update(reduced_converged=True,iterations=iterations,relative_displacement_error=error,full_force_residual=residual,
                    minimum_jacobian=float(jac.min()),passes_existing_numerical_limits=error<=.01 and residual<=.01 and float(jac.min())>0)
            except (RuntimeError,np.linalg.LinAlgError) as exc:row.update(reduced_converged=False,error=str(exc))
            rows.append(row)
        cases.append({'patient_id':patient,'state':'checked','model_sha256':meta['model_sha256'],'cases':rows})
    result={'cases':cases,'clinical_validation':False,'GUI_limit_changed':False,'pressure_limits_mmhg':[0,10],
        'thresholds':{'relative_displacement':.01,'full_force_residual':.01,'minimum_jacobian':0},
        'interpretation':'numerical extrapolation audit only; a failed pressure remains a failure, no tissue validation'}
    (out/'nonlinear_operating_envelope.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps(result),flush=True)


if __name__=='__main__':main()
