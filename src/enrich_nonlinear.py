"""Enrich with 2.5/5/10 mmHg full-FEM snapshots; hold 7.5 out for checks."""
from pathlib import Path
import json,hashlib,argparse
import numpy as np
import yaml
from .patient_reduced import PROBLEM_3D
from .project_paths import dataset_root
from .vtk_loader import build_xpbd_mesh,MMHG_TO_PA
from .nonlinear_reduced import polynomial_model,evaluate,full_energy_gradient,physics_recipe_digest
from .xpbd_solver import _add_pressure_forces


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--patient',type=int,default=9);args=parser.parse_args();tag=f'patient_{args.patient:02d}'
    recipe_at_start=physics_recipe_digest()
    code=Path(__file__).resolve().parents[1];out=code.parent/'03_분석결과'/'09_verified_upgrade'
    source=json.loads((out/f'{tag}_nonlinear_full_reference.json').read_text(encoding='utf-8'))
    if not source['passed'] or source.get('physics_recipe_sha256')!=recipe_at_start:raise RuntimeError('Full nonlinear FEM reference failed or is stale')
    data=dataset_root(code/'config.yaml',yaml.safe_load((code/'config.yaml').read_text(encoding='utf-8')))
    mesh=build_xpbd_mesh(data,args.patient);system,force,contract=PROBLEM_3D.build(mesh);free=np.flatnonzero(system.free);mass=1/system.inverse_mass[free]
    linear_info=json.loads((out/f'{tag}_3d_reduced.json').read_text(encoding='utf-8'))
    if linear_info['problem_contract']['problem_sha256']!=contract['problem_sha256']:raise RuntimeError('Linear basis conditions changed')
    linear=np.load(out/f'{tag}_3d_basis.npz')
    if not np.array_equal(linear['free'],free):raise RuntimeError('Linear basis DOF mapping changed')
    if not np.allclose(linear['shapes'].T@(mass[:,None]*linear['shapes']),np.eye(linear['shapes'].shape[1]),atol=1e-9):raise RuntimeError('Basis mass normalization failed')
    basis=[q.copy() for q in linear['shapes'].T]
    for pressure in (2.5,5.,10.):
        vector=np.load(out/f'{tag}_nonlinear_full_{pressure:g}mmhg.npz')['displacement'].ravel()[free].copy()
        for repeat in range(2):
            for column in basis:vector-=column*np.dot(column*mass,vector)
        norm=np.sqrt(np.dot(vector*mass,vector))
        if norm>1e-16:basis.append(vector/norm)
    reduced=np.column_stack(basis);full=np.zeros((system.rest.size,len(basis)));full[free]=reduced
    polynomial=polynomial_model(mesh.rest_points_m,mesh.tets,full,PROBLEM_3D.young_pa,PROBLEM_3D.poisson,mesh.pressure_triangles,10*MMHG_TO_PA)
    q=np.zeros(len(basis));checks=[]
    for pressure in (1.,2.5,3.5,5.,7.5,8.75,10.):
        scale=pressure/10
        for iteration in range(50):
            _,g,h,f,j=evaluate(q,polynomial);r=g-scale*f
            if np.linalg.norm(r)<1e-8*max(np.linalg.norm(f*scale),1e-30):break
            direction=np.linalg.solve(h-scale*j,-r);fraction=1.
            while fraction>=1e-7:
                trial=q+fraction*direction;_,ng,_,nf,_=evaluate(trial,polynomial)
                if np.linalg.norm(ng-scale*nf)<np.linalg.norm(r):break
                fraction*=.5
            if fraction<1e-7:raise RuntimeError('Enriched static solve failed')
            q=trial
        displacement=(full@q).reshape(-1,3);points=mesh.rest_points_m+displacement
        _,internal,jac=full_energy_gradient(mesh.rest_points_m,mesh.tets,points,PROBLEM_3D.young_pa,PROBLEM_3D.poisson)
        external=np.zeros_like(points);_add_pressure_forces(points,mesh.pressure_triangles,pressure*MMHG_TO_PA,-1.,external)
        expected=np.load(out/f'{tag}_nonlinear_full_{pressure:g}mmhg.npz')['displacement']
        error=float(np.linalg.norm(displacement-expected)/np.linalg.norm(expected))
        residual=float(np.linalg.norm((internal-external).ravel()[free])/np.linalg.norm(external.ravel()[free]))
        checks.append({'pressure_mmhg':pressure,'basis_training_case':pressure in (2.5,5.,10.),'relative_displacement_error_vs_full_nonlinear_FEM':error,
                       'full_force_residual':residual,'minimum_jacobian':float(jac.min())})
        print(json.dumps(checks[-1]),flush=True)
    if physics_recipe_digest()!=recipe_at_start:raise RuntimeError('Physics code changed during verification')
    report={'patient_id':args.patient,'physics_recipe_sha256':recipe_at_start,'rank':len(basis),'training_pressures_mmhg':[2.5,5.,10.],
            'held_out_pressures_mmhg':[1.,3.5,7.5,8.75],'pressure_checks_are_blind':False,
            'cases':checks,'passed':all(c['relative_displacement_error_vs_full_nonlinear_FEM']<=.01 and c['minimum_jacobian']>0 for c in checks),
            'force_residual_target':.01,'all_full_force_residuals_pass':all(c['full_force_residual']<=.01 for c in checks),
            'full_dynamic_FEM_validation':False,'clinical_validation':False}
    np.savez_compressed(out/f'{tag}_nonlinear_enriched_model.npz',shapes=full,free=free,**polynomial)
    report['model_sha256']=hashlib.sha256((out/f'{tag}_nonlinear_enriched_model.npz').read_bytes()).hexdigest()
    (out/f'{tag}_nonlinear_enriched.json').write_text(json.dumps(report,indent=2),encoding='utf-8')


if __name__=='__main__':main()
