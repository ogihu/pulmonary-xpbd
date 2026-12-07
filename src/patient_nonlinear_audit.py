"""Full-space StVK equilibrium and exact reduced polynomial diagnostics.

Kept offline until spatial residual gates pass. This does not silently activate
unvalidated nonlinear physics in the fast Unity runtime.
"""
from pathlib import Path
import argparse,json
import numpy as np
import yaml
from .project_paths import dataset_root
from .vtk_loader import build_xpbd_mesh,MMHG_TO_PA
from .patient_reduced import PROBLEM_3D,prepare_reduction
from .nonlinear_reduced import polynomial_model,evaluate,full_energy_gradient
from .xpbd_solver import _add_pressure_forces


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--patient',type=int,default=9);args=parser.parse_args()
    code=Path(__file__).resolve().parents[1];out=code.parent/'03_분석결과'/'09_verified_upgrade'
    data=dataset_root(code/'config.yaml',yaml.safe_load((code/'config.yaml').read_text(encoding='utf-8')))
    mesh=build_xpbd_mesh(data,args.patient);system,force,contract=PROBLEM_3D.build(mesh)
    saved=np.load(out/f'patient_{args.patient:02d}_3d_basis.npz');basis=saved['shapes']
    fullbasis=np.zeros((system.rest.size,basis.shape[1]));fullbasis[saved['free']]=basis
    print('Building exact projected StVK polynomial',flush=True)
    polynomial=polynomial_model(mesh.rest_points_m,mesh.tets,fullbasis,206000,.45,mesh.pressure_triangles,10*MMHG_TO_PA)
    q=saved['modal_force']/saved['values']
    for iteration in range(60):
        _,g,h,f,j=evaluate(q,polynomial);r=g-f
        if np.linalg.norm(r)/max(np.linalg.norm(f),1e-30)<1e-8:break
        direction=np.linalg.solve(h-j,-r);alpha=1.
        while alpha>1e-6:
            trial=q+alpha*direction;_,ng,_,nf,_=evaluate(trial,polynomial)
            if np.linalg.norm(ng-nf)<np.linalg.norm(r):break
            alpha*=.5
        if alpha<=1e-6:raise RuntimeError('Reduced nonlinear static line search')
        q=trial
    points=mesh.rest_points_m+(fullbasis@q).reshape(-1,3)
    _,internal,jac=full_energy_gradient(mesh.rest_points_m,mesh.tets,points,206000,.45)
    follower=np.zeros_like(points);_add_pressure_forces(points,mesh.pressure_triangles,10*MMHG_TO_PA,-1.,follower)
    free=system.free;residual=float(np.linalg.norm((internal-follower).ravel()[free])/np.linalg.norm(follower.ravel()[free]))
    projected=float(np.linalg.norm(fullbasis.T@(internal-follower).ravel())/max(np.linalg.norm(fullbasis.T@follower.ravel()),1e-30))
    linear=(fullbasis@(saved['modal_force']/saved['values'])).reshape(-1,3)
    result={'patient_id':args.patient,'constitutive':'geometrically_nonlinear_StVK_not_arterial_tissue_fit',
            'follower_pressure_current_area':True,'all_nodes_Z_fixed':False,'rank':basis.shape[1],
            'projected_static_force_residual':projected,'full_space_static_force_residual':residual,
            'minimum_jacobian':float(jac.min()),'inverted_tets':int((jac<=0).sum()),
            'linear_vs_nonlinear_projected_displacement_difference':float(np.linalg.norm(points-mesh.rest_points_m-linear)/np.linalg.norm(linear)),
            'nonlinear_activation_allowed':residual<=.01 and np.all(jac>0),
            'full_nonlinear_FEM_trajectory_verified':False,'initial_stress':'zero',
            'clinical_validation':False,'implemented_in_Unity':False}
    (out/f'patient_{args.patient:02d}_nonlinear_audit.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    np.savez_compressed(out/f'patient_{args.patient:02d}_nonlinear_polynomial.npz',**polynomial)
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
