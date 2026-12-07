"""Offline full-space finite-deformation force equilibrium with follower load.

Preconditioned force iterations; convergence and inversion checks are mandatory.
This is not an initial-stress recovery or patient tissue constitutive fit.
"""
from pathlib import Path
import json,argparse
import numpy as np
import yaml
from .patient_reduced import PROBLEM_3D,prepare_reduction
from .nonlinear_reduced import full_energy_gradient,physics_recipe_digest
from .vtk_loader import build_xpbd_mesh,MMHG_TO_PA
from .project_paths import dataset_root
from .xpbd_solver import _add_pressure_forces
from .nonlinear_tangent import prepare_state,action
from scipy.sparse.linalg import LinearOperator,gmres


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--patient',type=int,default=9)
    parser.add_argument('--pressures',default='1,2.5,3.5,5,7.5,8.75,10,12.5,15,20');args=parser.parse_args()
    pressures=sorted(set(float(p) for p in args.pressures.split(',')))
    if not pressures or min(pressures)<=0 or not np.isfinite(pressures).all():raise ValueError('Invalid pressure sweep')
    tag=f'patient_{args.patient:02d}'
    recipe_at_start=physics_recipe_digest()
    code=Path(__file__).resolve().parents[1];out=code.parent/'03_분석결과'/'09_verified_upgrade'
    data=dataset_root(code/'config.yaml',yaml.safe_load((code/'config.yaml').read_text(encoding='utf-8')))
    mesh=build_xpbd_mesh(data,args.patient);system,force,contract=PROBLEM_3D.build(mesh)
    model=prepare_reduction(system,force,rank=1);free=model['free'];u=np.zeros(system.rest.size);cases=[]
    def equation(displacement,pressure):
        points=mesh.rest_points_m+displacement.reshape(-1,3)
        energy,internal,jac=full_energy_gradient(mesh.rest_points_m,mesh.tets,points,PROBLEM_3D.young_pa,PROBLEM_3D.poisson)
        external=np.zeros_like(points);_add_pressure_forces(points,mesh.pressure_triangles,pressure*MMHG_TO_PA,-1.,external)
        r=(internal-external).ravel()[free];norm=float(np.linalg.norm(r)/max(np.linalg.norm(external.ravel()[free]),1e-30))
        return r,norm,jac
    for pressure in pressures:
        success=False;history=[]
        for iteration in range(100):
            residual,norm,jac=equation(u,pressure);history.append(norm)
            if iteration%5==0:print(json.dumps({'pressure':pressure,'iteration':iteration,'relative_residual':norm}),flush=True)
            if norm<1e-5 and np.all(jac>0):success=True;break
            points=mesh.rest_points_m+u.reshape(-1,3)
            state=prepare_state(mesh.rest_points_m,mesh.tets,points,PROBLEM_3D.young_pa,PROBLEM_3D.poisson)
            def matvec(value):
                full=np.zeros(system.rest.size);full[free]=value
                return action(mesh.tets,mesh.pressure_triangles,points,full.reshape(-1,3),state,pressure*MMHG_TO_PA).ravel()[free]
            operator=LinearOperator((len(free),len(free)),matvec=matvec,dtype=float)
            preconditioner=LinearOperator(operator.shape,matvec=model['factor'].solve,dtype=float)
            direction,info=gmres(operator,-residual,M=preconditioner,rtol=.01,atol=0,restart=30,maxiter=5)
            if info!=0:break
            fraction=1.
            while fraction>=1/4096:
                trial=u.copy();trial[free]+=fraction*direction
                _,next_norm,next_jac=equation(trial,pressure)
                if next_norm<norm and np.all(next_jac>0):break
                fraction*=.5
            if fraction<1/4096:break
            u=trial
        cases.append({'pressure_mmhg':pressure,'within_current_runtime_range':pressure<=10,'passed':success,'force_residual':norm,
                      'minimum_jacobian':float(jac.min()),'iterations':iteration,'history':history})
        np.savez_compressed(out/f'{tag}_nonlinear_full_{pressure:g}mmhg.npz',displacement=u.reshape(-1,3))
        if not success:break
    if physics_recipe_digest()!=recipe_at_start:raise RuntimeError('Physics code changed during verification')
    required=[p for p in pressures if p<=10];completed={c['pressure_mmhg']:c['passed'] for c in cases}
    result={'patient_id':args.patient,'physics_recipe_sha256':recipe_at_start,'scope':'full_space_3D_StVK_static_equilibrium_with_current_area_pressure',
            'requested_pressures_mmhg':pressures,'not_attempted_pressures_mmhg':[p for p in pressures if p not in completed],
            'force_residual_target':1e-5,'cases':cases,'passed':bool(required) and all(completed.get(p,False) for p in required),
            'clinical_validation':False,'initial_stress':'zero','time_trajectory_validated':False}
    (out/f'{tag}_nonlinear_full_reference.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
