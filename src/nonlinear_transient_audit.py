"""Matched full nonlinear FEM vs enriched reduced implicit/XPBD KKT dynamics."""
from pathlib import Path
import json,time,hashlib,argparse
import numpy as np
import yaml
from scipy.sparse.linalg import LinearOperator,gmres
from .patient_reduced import PROBLEM_3D,DAMPING_RATE,prepare_reduction,retention,pressure_protocol
from .nonlinear_reduced import full_energy_gradient,step as reduced_step,physics_recipe_digest
from .nonlinear_tangent import prepare_state,action
from .vtk_loader import build_xpbd_mesh,MMHG_TO_PA
from .project_paths import dataset_root
from .xpbd_solver import _add_pressure_forces


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--patient',type=int,default=9)
    parser.add_argument('--protocol',choices=('filtered_release','smooth','ramp','release'),default='filtered_release')
    parser.add_argument('--amplitude',type=float,default=10.);parser.add_argument('--seconds',type=float,default=1.);args=parser.parse_args()
    if not np.isfinite([args.amplitude,args.seconds]).all() or args.amplitude<=0 or args.seconds<=0:raise ValueError('Invalid protocol')
    tag=f'patient_{args.patient:02d}'
    suffix='' if (args.protocol=='filtered_release' and args.amplitude==10 and args.seconds==1) else f'_{args.protocol}_{args.amplitude:g}mmhg_{args.seconds:g}s'
    recipe_at_start=physics_recipe_digest()
    code=Path(__file__).resolve().parents[1];out=code.parent/'03_분석결과'/'09_verified_upgrade'
    data=dataset_root(code/'config.yaml',yaml.safe_load((code/'config.yaml').read_text(encoding='utf-8')))
    mesh=build_xpbd_mesh(data,args.patient);system,force,contract=PROBLEM_3D.build(mesh);model=prepare_reduction(system,force,rank=1)
    saved=np.load(out/f'{tag}_nonlinear_enriched_model.npz');polynomial={k:saved[k] for k in ('k','cubic','quartic','f0','f1','f2')}
    model_sha=hashlib.sha256((out/f'{tag}_nonlinear_enriched_model.npz').read_bytes()).hexdigest()
    enriched=json.loads((out/f'{tag}_nonlinear_enriched.json').read_text(encoding='utf-8'))
    if enriched.get('physics_recipe_sha256')!=recipe_at_start or enriched.get('model_sha256')!=model_sha:
        raise RuntimeError('Enriched nonlinear model is stale')
    shape=saved['shapes'];rank=shape.shape[1];free=model['free'];massdt=model['mass']/model['dt']**2;dt=model['dt']
    u=np.zeros(len(free));v=u.copy();q=np.zeros(rank);rv=q.copy();err2=0.;ref2=0.;peak=0.;maxref=0.;history=[];full_seconds=0.;reduced_seconds=0.
    signature=hashlib.sha256((out/f'{tag}_nonlinear_enriched_model.npz').read_bytes()+repr((args.patient,args.protocol,args.amplitude,args.seconds)).encode()+b''.join((code/'src'/name).read_bytes() for name in ('nonlinear_transient_audit.py','nonlinear_tangent.py','nonlinear_reduced.py','patient_reduced.py'))).hexdigest()
    checkpoint=out/f'{tag}_nonlinear_transient_checkpoint{suffix}.npz';begin=1;steps=round(args.seconds/dt)
    if steps<1:raise ValueError('Protocol shorter than one step')
    min_jacobian=1.;maximum_node_error_mm=0.
    if checkpoint.exists():
        previous=np.load(checkpoint)
        if str(previous['signature'])==signature:
            u=previous['u'];v=previous['v'];q=previous['q'];rv=previous['rv'];begin=int(previous['index'])+1
            err2,ref2,peak,maxref,full_seconds,reduced_seconds=previous['totals'];history=json.loads(str(previous['history']))
            min_jacobian,maximum_node_error_mm=previous['geometry']
            print(f'Resuming full nonlinear transient at step {begin}',flush=True)
    absolute_force_tolerance=1e-10  # N; prevents near-rest floating-point noise from failing release
    for index in range(begin,steps+1):
        pressure=args.amplitude*pressure_protocol(index*dt,args.protocol);scale=pressure/10
        start=time.perf_counter();pred=u+retention(dt)*dt*v;trial=u.copy();converged=False
        def equation(value):
            displacement=np.zeros(system.rest.size);displacement[free]=value;points=mesh.rest_points_m+displacement.reshape(-1,3)
            _,internal,jac=full_energy_gradient(mesh.rest_points_m,mesh.tets,points,PROBLEM_3D.young_pa,PROBLEM_3D.poisson)
            external=np.zeros_like(points);_add_pressure_forces(points,mesh.pressure_triangles,pressure*MMHG_TO_PA,-1.,external)
            residual=massdt*(value-pred)+(internal-external).ravel()[free]
            balance=float(np.linalg.norm(residual)/max(np.linalg.norm(massdt*pred+external.ravel()[free]),1e-8))
            return residual,balance,jac,points
        if scale==0 and np.linalg.norm(u)+np.linalg.norm(v)<1e-14:trial[:]=0;balance=0.;converged=True
        else:
            for iteration in range(12):
                residual,balance,jac,points=equation(trial)
                if (balance<1e-5 or np.linalg.norm(residual)<=absolute_force_tolerance) and np.all(jac>0):converged=True;break
                state=prepare_state(mesh.rest_points_m,mesh.tets,points,PROBLEM_3D.young_pa,PROBLEM_3D.poisson)
                def matvec(value):
                    full=np.zeros(system.rest.size);full[free]=value
                    return massdt*value+action(mesh.tets,mesh.pressure_triangles,points,full.reshape(-1,3),state,pressure*MMHG_TO_PA).ravel()[free]
                operator=LinearOperator((len(free),len(free)),matvec=matvec,dtype=float)
                pre=LinearOperator(operator.shape,matvec=model['factor'].solve,dtype=float)
                delta,info=gmres(operator,-residual,M=pre,rtol=.001,atol=0,restart=30,maxiter=4)
                if info!=0:break
                fraction=1.
                while fraction>=1/4096:
                    candidate=trial+fraction*delta;_,next_balance,next_jac,_=equation(candidate)
                    if next_balance<balance and np.all(next_jac>0):break
                    fraction*=.5
                if fraction<1/4096:break
                trial=candidate
        full_seconds+=time.perf_counter()-start
        if not converged:
            failure={'patient_id':args.patient,'passed':False,'failed_step':index,'protocol':args.protocol,'amplitude_mmhg':args.amplitude,
                     'reason':'full_FEM_nonconvergence','relative_force_residual':balance,'physics_recipe_sha256':recipe_at_start,'model_sha256':model_sha}
            (out/f'{tag}_nonlinear_transient{suffix}.json').write_text(json.dumps(failure,indent=2),encoding='utf-8')
            raise RuntimeError(f'Full nonlinear FEM failed at step {index}, residual {balance}')
        if 'jac' in locals():min_jacobian=min(min_jacobian,float(jac.min()))
        v=(trial-u)/dt;u=trial
        start=time.perf_counter();q,rv,it=reduced_step(q,rv,scale,polynomial,dt,DAMPING_RATE);predicted=(shape@q)[free];reduced_seconds+=time.perf_counter()-start
        error=np.linalg.norm(predicted-u);norm=np.linalg.norm(u);err2+=error**2;ref2+=norm**2;peak=max(peak,error);maxref=max(maxref,norm)
        nodal_error=np.zeros(system.rest.size);nodal_error[free]=predicted-u
        maximum_node_error_mm=max(maximum_node_error_mm,float(np.linalg.norm(nodal_error.reshape(-1,3),axis=1).max()*1000))
        if index%12==0:
            history.append({'step':index,'relative_trajectory_l2_so_far':float(np.sqrt(err2/max(ref2,1e-30))),'FEM_residual':balance})
            print(json.dumps(history[-1]),flush=True)
            (out/f'{tag}_nonlinear_transient_progress{suffix}.json').write_text(json.dumps(history,indent=2),encoding='utf-8')
            np.savez_compressed(checkpoint,signature=signature,index=index,u=u,v=v,q=q,rv=rv,
                totals=np.array([err2,ref2,peak,maxref,full_seconds,reduced_seconds]),geometry=np.array([min_jacobian,maximum_node_error_mm]),history=json.dumps(history))
    relative=float(np.sqrt(err2/max(ref2,1e-30)));peak_relative=float(peak/max(maxref,1e-30))
    if hashlib.sha256((out/f'{tag}_nonlinear_enriched_model.npz').read_bytes()).hexdigest()!=model_sha:
        raise RuntimeError('Nonlinear model changed during verification')
    if physics_recipe_digest()!=recipe_at_start:raise RuntimeError('Physics code changed during verification')
    report={'patient_id':args.patient,'physics_recipe_sha256':recipe_at_start,'model_sha256':model_sha,'steps':steps,'seconds':args.seconds,
            'protocol':args.protocol,'amplitude_mmhg':args.amplitude,'relative_trajectory_l2':relative,
            'maximum_nodal_error_mm':maximum_node_error_mm,'nodal_vector_RMSE_mm':float(np.sqrt(err2/(len(mesh.rest_points_m)*steps))*1000),
            'minimum_FEM_jacobian':min_jacobian,
            'peak_error_over_peak_reference':peak_relative,'passed':relative<=.01 and peak_relative<=.01,
            'full_nonlinear_FEM_seconds':full_seconds,'reduced_nonlinear_and_reconstruction_seconds':reduced_seconds,
            'current_area_pressure':True,'all_nodes_Z_fixed':False,'clinical_validation':False,'history':history,
            'FEM_relative_force_tolerance':1e-5,'FEM_absolute_force_tolerance_N':absolute_force_tolerance}
    (out/f'{tag}_nonlinear_transient{suffix}.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(report,indent=2))


if __name__=='__main__':main()
