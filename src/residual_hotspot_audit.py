"""Locate force residuals on the free DOFs without reclassifying anatomy."""
from pathlib import Path
import argparse,json
import numpy as np
import yaml
from .operating_envelope_audit import equilibrium
from .patient_reduced import PROBLEM_3D
from .nonlinear_reduced import full_energy_gradient,physics_recipe_digest
from .project_paths import dataset_root
from .vtk_loader import build_xpbd_mesh,MMHG_TO_PA
from .xpbd_solver import _add_pressure_forces


def main():
    p=argparse.ArgumentParser();p.add_argument('--patient',type=int,default=42);a=p.parse_args()
    code=Path(__file__).resolve().parents[1];out=code.parent/'03_분석결과'/'09_verified_upgrade';tag=f'patient_{a.patient:02d}'
    meta=json.loads((out/f'{tag}_nonlinear_enriched.json').read_text(encoding='utf-8'))
    if meta.get('physics_recipe_sha256')!=physics_recipe_digest():raise RuntimeError('Stale physics')
    saved=np.load(out/f'{tag}_nonlinear_enriched_model.npz');model={k:saved[k] for k in ('k','cubic','quartic','f0','f1','f2')}
    root=dataset_root(code/'config.yaml',yaml.safe_load((code/'config.yaml').read_text(encoding='utf-8')));mesh=build_xpbd_mesh(root,a.patient)
    free=saved['free'];free_mask=np.zeros(mesh.rest_points_m.size,dtype=bool);free_mask[free]=True;free_nodes=free_mask.reshape(-1,3).any(axis=1)
    adjacent=np.zeros(len(free_nodes),dtype=bool);fixed=~free_nodes
    adjacent[np.unique(mesh.tets[fixed[mesh.tets].any(axis=1)])]=True;adjacent&=free_nodes
    rows=[];q=np.zeros(saved['shapes'].shape[1])
    for pressure in (1.,3.5,7.5,8.75):
        q,_=equilibrium(model,q,pressure/10);u=(saved['shapes']@q).reshape(-1,3);points=mesh.rest_points_m+u
        _,internal,_=full_energy_gradient(mesh.rest_points_m,mesh.tets,points,PROBLEM_3D.young_pa,PROBLEM_3D.poisson)
        external=np.zeros_like(points);_add_pressure_forces(points,mesh.pressure_triangles,pressure*MMHG_TO_PA,-1.,external)
        residual=(internal-external).ravel();residual[~free_mask]=0;norms=np.linalg.norm(residual.reshape(-1,3),axis=1);total=float(np.sum(norms**2));order=np.argsort(norms)[::-1]
        count=max(1,int(np.ceil(free_nodes.sum()*.01)));expected=np.load(out/f'{tag}_nonlinear_full_{pressure:g}mmhg.npz')['displacement']
        rows.append({'pressure_mmhg':pressure,'relative_displacement_error':float(np.linalg.norm(u-expected)/np.linalg.norm(expected)),
            'force_residual_relative':float(np.linalg.norm(residual)/np.linalg.norm(external.ravel()[free])),
            'squared_residual_share_top_1pct_free_nodes':float(np.sum(norms[order[:count]]**2)/total),
            'squared_residual_share_fixed_end_adjacent_free_nodes':float(np.sum(norms[adjacent]**2)/total),
            'fixed_end_adjacent_free_nodes':int(adjacent.sum()),'free_nodes':int(free_nodes.sum()),
            'top_nodes':[{'mesh_node_index_zero_based':int(i),'rest_coordinate_mm':(mesh.rest_points_m[i]*1000).tolist(),
                          'force_residual_N':float(norms[i]),'fixed_end_adjacent':bool(adjacent[i])} for i in order[:10]]})
    result={'patient_id':a.patient,'physics_recipe_sha256':physics_recipe_digest(),'cases':rows,
        'patient_excluded':False,'boundary_conditions_changed':False,'anatomic_branch_labels_inferred':False,
        'interpretation':'descriptive residual localization; does not prove a biological patient abnormality'}
    (out/f'{tag}_residual_hotspots.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps([{k:v for k,v in r.items() if k!='top_nodes'} for r in rows]),flush=True)


if __name__=='__main__':main()
