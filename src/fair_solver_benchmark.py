"""Isolated FP64, same-mesh/BC/load/dt linear FEM–ROM–XPBD comparison.

Linear control experiment only. It never asserts a nonlinear XPBD speedup.
Each method runs in its own process; unmet accuracy budgets have no speedup claim.
"""
import argparse,json,time,subprocess,sys,os,hashlib
from pathlib import Path
import numpy as np
from scipy.sparse.linalg import splu,cg
from scipy.linalg import cho_factor,cho_solve
from .project import CODE,OUT
from .extended_reference_run import EXT
from .vtk_loader import build_xpbd_mesh,MMHG_TO_PA
from .project_paths import dataset_root
from .fast_fem_kernels import FastStVK
from .fem_discretization import preconditioner_matrix,rigid_modes
from .verified_linear import prepare,project,internal_force
from .process_memory import memory
import yaml


def metrics(u,fixture,system=None,matrix=None):
    expected=fixture['expected'];free=fixture['free'];f=fixture['force'];massdt=fixture['massdt'];flat=u.ravel()
    if matrix is not None:
        force_error=matrix@flat[free]-f[free]
    else:
        if system is None:system=prepare(fixture['rest'],fixture['tets'],206000.,.45,1000.,np.repeat(fixture['fixed'][:,None],3,axis=1))
        force_error=internal_force(flat,system.dofs,system.rows)[free]+massdt*flat[free]-f[free]
    relative=float(np.linalg.norm(u-expected)/np.linalg.norm(expected));residual=float(np.linalg.norm(force_error)/np.linalg.norm(f[free]))
    return {'relative_displacement_L2':relative,'relative_equilibrium_residual':residual,'maximum_node_error_mm':float(np.linalg.norm(u-expected,axis=1).max()*1000),
            'accuracy_gate_pass':relative<=.01 and residual<=.01}


def worker(patient,method):
    path=EXT/f'fair_linear_patient_{patient:02d}_fixture.npz';fixture=dict(np.load(path));baseline=memory();started=time.perf_counter();times=[];frontier=[]
    rest,tets,fixed,free,force=[fixture[k] for k in ('rest','tets','fixed','free','force')];dt=1/240;warm=0.;system=None
    if method in ('FEM_LU','FEM_CG_AMG'):
        backend=FastStVK(rest,tets,fixture['faces'])
        for key in ('f','s','g','j','out','u','mass'):delattr(backend,key)
        matrix,nodes,_=preconditioner_matrix(backend,fixed,1000.,dt)
        if method=='FEM_CG_AMG':
            import pyamg
            hierarchy=pyamg.smoothed_aggregation_solver(matrix,B=rigid_modes(rest[nodes]),max_coarse=100,symmetry='symmetric');pre=hierarchy.aspreconditioner();setup=time.perf_counter()-started
            u=np.zeros_like(rest);last_elapsed=0.
            for tolerance in (1e-2,1e-3,1e-4,1e-6):
                now=time.perf_counter();solution,info=cg(matrix,force[free],M=pre,rtol=tolerance,atol=0,maxiter=5000);elapsed=time.perf_counter()-now
                last_elapsed=elapsed;u.ravel()[free]=solution
                row=dict(relative_solver_tolerance=tolerance,solver_info=int(info),online_seconds=elapsed,**metrics(u,fixture,matrix=matrix));frontier.append(row)
                if info:continue
                if row['accuracy_gate_pass']:
                    times=[elapsed]
                    for _ in range(2):
                        now=time.perf_counter();solution,info=cg(matrix,force[free],M=pre,rtol=tolerance,atol=0,maxiter=5000);u.ravel()[free]=solution;times.append(time.perf_counter()-now)
                        if info:raise RuntimeError('CG timing repeat failed to converge')
                    break
            if not times:times=[last_elapsed]
        else:
            factor=splu(matrix.tocsc());setup=time.perf_counter()-started
    if method=='FEM_LU':
        factor.solve(force[free])
        for _ in range(3):
            now=time.perf_counter();u=np.zeros_like(rest);u.ravel()[free]=factor.solve(force[free]);times.append(time.perf_counter()-now)
    elif method=='ROM':
        variant='candidate' if patient==15 else 'enriched';data=dict(np.load(OUT/f'patient_{patient:02d}_nonlinear_{variant}_model.npz'))
        shapes=data['shapes'];factor=cho_factor(np.eye(shapes.shape[1])+dt**2*data['k']);load=shapes.T@force
        setup=time.perf_counter()-started;shapes@cho_solve(factor,dt**2*load)
        for _ in range(3):
            now=time.perf_counter();u=(shapes@cho_solve(factor,dt**2*load)).reshape(-1,3);times.append(time.perf_counter()-now)
    elif method=='XPBD_scalar':
        system=prepare(rest,tets,206000.,.45,1000.,np.repeat(fixed[:,None],3,axis=1));setup=time.perf_counter()-started
        now=time.perf_counter();project(np.zeros(rest.size),system.dofs,system.rows,system.inverse_mass,dt,1);warm=time.perf_counter()-now
        for iterations in (10,40,160,640,2560):
            now=time.perf_counter();value=dt**2*system.inverse_mass*force;u=project(value,system.dofs,system.rows,system.inverse_mass,dt,iterations).reshape(-1,3);elapsed=time.perf_counter()-now
            row=dict(iterations=iterations,online_seconds=elapsed,**metrics(u,fixture,system));frontier.append(row)
            if row['accuracy_gate_pass']:
                times=[elapsed]
                for _ in range(2):
                    now=time.perf_counter();u=project(dt**2*system.inverse_mass*force,system.dofs,system.rows,system.inverse_mass,dt,iterations).reshape(-1,3);times.append(time.perf_counter()-now)
                break
            if elapsed>120:break
        if not times:times=[frontier[-1]['online_seconds']]
    elif method!='FEM_CG_AMG':raise ValueError('Unknown method')
    # Snapshot memory before the independent force check assembles any helper data.
    used=memory();result={'patient_id':patient,'method':method,'setup_seconds':setup,'JIT_warmup_seconds':warm,'online_seconds':times,
        'median_online_seconds':float(np.median(times)),'memory_before_method':baseline,'memory_after_method':used,'peak_increment_MB':max(0.,used['peak_working_set_MB']-baseline['peak_working_set_MB']),
        'frontier':frontier,'physics':'linear_small_strain_fixed_reference_pressure_same_tets_ends_XYZ_fixed','dt_seconds':dt,'pressure_mmhg':10.,'precision':'FP64',
        'reconstruction_included':True,'verification_time_excluded_for_all_methods':True,'nonlinear_XPBD_advantage_claimed':False,**metrics(u,fixture,system)}
    result['model_time_over_online_wall']=dt/result['median_online_seconds']
    result['implementation_sha256']=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    (EXT/f'fair_linear_patient_{patient:02d}_{method}.json').write_text(json.dumps(result,indent=2),encoding='utf-8');print(json.dumps(result),flush=True)


def main():
    p=argparse.ArgumentParser();p.add_argument('--patient',type=int,default=9);p.add_argument('--worker',choices=('FEM_LU','FEM_CG_AMG','ROM','XPBD_scalar'));a=p.parse_args()
    if a.worker:worker(a.patient,a.worker);return
    EXT.mkdir(exist_ok=True);root=dataset_root(CODE/'config.yaml',yaml.safe_load((CODE/'config.yaml').read_text(encoding='utf-8')));mesh=build_xpbd_mesh(root,a.patient)
    backend=FastStVK(mesh.rest_points_m,mesh.tets,mesh.pressure_triangles);matrix,nodes,mass=preconditioner_matrix(backend,mesh.fixed_mask,1000.,1/240);free=(nodes[:,None]*3+np.arange(3)).ravel()
    from .xpbd_solver import _add_pressure_forces
    f=np.zeros_like(mesh.rest_points_m);_add_pressure_forces(mesh.rest_points_m,mesh.pressure_triangles,10*MMHG_TO_PA,-1.,f)
    factor=splu(matrix.tocsc());expected=np.zeros_like(f);expected.ravel()[free]=factor.solve(f.ravel()[free]);del factor,matrix,backend
    np.savez_compressed(EXT/f'fair_linear_patient_{a.patient:02d}_fixture.npz',rest=mesh.rest_points_m,tets=mesh.tets,faces=mesh.pressure_triangles,fixed=mesh.fixed_mask,
        free=free,force=f.ravel(),massdt=np.repeat(mass[nodes],3)/(1/240)**2,expected=expected)
    # Release all large preparation objects before isolated workers start.
    del mesh,expected,f;import gc;gc.collect()
    env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1');rows=[]
    for method in ('FEM_LU','FEM_CG_AMG','ROM','XPBD_scalar'):
        subprocess.run([sys.executable,'-m','src.fair_solver_benchmark','--patient',str(a.patient),'--worker',method],cwd=CODE,env=env,check=True)
        rows.append(json.loads((EXT/f'fair_linear_patient_{a.patient:02d}_{method}.json').read_text(encoding='utf-8')))
    reference=rows[0]['median_online_seconds']
    for row in rows:row['speedup_at_target_accuracy']=reference/row['median_online_seconds'] if row['accuracy_gate_pass'] else None
    result={'patient_id':a.patient,'methods':rows,'same_physics_and_error_targets':True,'CPU_threads':1,'allowed_displacement_error':.01,'allowed_force_residual':.01,
        'setup_and_warmup_reported_separately':True,'independent_process_per_method':True,'scope':'linear controlled comparison, not nonlinear or Unity FPS'}
    (EXT/f'fair_linear_patient_{a.patient:02d}.json').write_text(json.dumps(result,indent=2),encoding='utf-8')


if __name__=='__main__':main()
