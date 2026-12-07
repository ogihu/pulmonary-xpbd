"""Experimental snapshot enrichment; never overwrite the active validated model."""
from pathlib import Path
import argparse,hashlib,json,time
import numpy as np
import yaml
from .operating_envelope_audit import equilibrium
from .nonlinear_reduced import polynomial_model,full_energy_gradient,physics_recipe_digest
from .patient_reduced import PROBLEM_3D
from .project_paths import dataset_root
from .vtk_loader import build_xpbd_mesh,MMHG_TO_PA
from .xpbd_solver import _add_pressure_forces


def main():
    p=argparse.ArgumentParser();p.add_argument('--patient',type=int,default=42);a=p.parse_args();started=time.perf_counter()
    code=Path(__file__).resolve().parents[1];out=code.parent/'03_분석결과'/'09_verified_upgrade';tag=f'patient_{a.patient:02d}'
    info=json.loads((out/f'{tag}_nonlinear_enriched.json').read_text(encoding='utf-8'))
    if info.get('physics_recipe_sha256')!=physics_recipe_digest():raise RuntimeError('Stale base model')
    root=dataset_root(code/'config.yaml',yaml.safe_load((code/'config.yaml').read_text(encoding='utf-8')));mesh=build_xpbd_mesh(root,a.patient)
    original=np.load(out/f'{tag}_nonlinear_enriched_model.npz');free=original['free']
    # Reuse the identical lumped mass definition without building/factoring global stiffness.
    dm=np.stack([mesh.rest_points_m[mesh.tets[:,i]]-mesh.rest_points_m[mesh.tets[:,0]] for i in (1,2,3)],axis=2)
    node_mass=np.zeros(len(mesh.rest_points_m));volume=np.abs(np.linalg.det(dm))/6
    for i in range(4):np.add.at(node_mass,mesh.tets[:,i],PROBLEM_3D.density_kg_m3*volume/4)
    mass=np.repeat(node_mass,3)[free];columns=[v.copy() for v in original['shapes'][free].T]
    added=[]
    for pressure in (1.,7.5):
        vector=np.load(out/f'{tag}_nonlinear_full_{pressure:g}mmhg.npz')['displacement'].ravel()[free].copy()
        for repeat in range(2):
            for column in columns:vector-=column*np.dot(column*mass,vector)
        norm=np.sqrt(np.dot(vector*mass,vector))
        if norm>1e-16:columns.append(vector/norm);added.append(pressure)
    shapes=np.zeros((mesh.rest_points_m.size,len(columns)));shapes[free]=np.column_stack(columns)
    if not np.allclose(shapes[free].T@(mass[:,None]*shapes[free]),np.eye(len(columns)),atol=1e-8):raise RuntimeError('Candidate mass normalization failed')
    model=polynomial_model(mesh.rest_points_m,mesh.tets,shapes,PROBLEM_3D.young_pa,PROBLEM_3D.poisson,mesh.pressure_triangles,10*MMHG_TO_PA)
    rows=[];q=np.zeros(len(columns))
    for pressure in (1.,2.5,3.5,5.,7.5,8.75,10.):
        q,_=equilibrium(model,q,pressure/10);u=(shapes@q).reshape(-1,3);points=mesh.rest_points_m+u
        expected=np.load(out/f'{tag}_nonlinear_full_{pressure:g}mmhg.npz')['displacement'];_,internal,jac=full_energy_gradient(mesh.rest_points_m,mesh.tets,points,PROBLEM_3D.young_pa,PROBLEM_3D.poisson)
        external=np.zeros_like(points);_add_pressure_forces(points,mesh.pressure_triangles,pressure*MMHG_TO_PA,-1.,external)
        error=float(np.linalg.norm(u-expected)/np.linalg.norm(expected));residual=float(np.linalg.norm((internal-external).ravel()[free])/np.linalg.norm(external.ravel()[free]))
        rows.append({'pressure_mmhg':pressure,'training_snapshot':pressure in (1.,2.5,5.,7.5,10.),'relative_displacement_error':error,'full_force_residual':residual,'minimum_jacobian':float(jac.min())})
    path=out/f'{tag}_nonlinear_candidate_model.npz';np.savez_compressed(path,shapes=shapes,free=free,**model)
    result={'patient_id':a.patient,'rank':len(columns),'added_snapshot_pressures':added,'physics_recipe_sha256':physics_recipe_digest(),
        'candidate_algorithm_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'model_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),
        'checks_are_blind':False,'training_pressures_mmhg':[1,2.5,5,7.5,10],'check_pressures_mmhg':[3.5,8.75],
        'cases':rows,'static_gates_pass':all(r['relative_displacement_error']<=.01 and r['full_force_residual']<=.01 and r['minimum_jacobian']>0 for r in rows),
        'active_model_overwritten':False,'runtime_published':False,'full_dynamic_validated':False,'clinical_validation':False,'preparation_seconds':time.perf_counter()-started}
    (out/f'{tag}_nonlinear_candidate.json').write_text(json.dumps(result,indent=2),encoding='utf-8');print(json.dumps(result),flush=True)


if __name__=='__main__':main()
