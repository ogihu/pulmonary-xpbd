"""Full nonlinear FEM spatial refinement; fixed polyhedral geometry and BCs."""
import argparse,json,time
import numpy as np
from scipy.sparse.linalg import LinearOperator,gmres
from .fast_fem_solver import FullReference,engine_digest
from .fem_discretization import refine
from .extended_reference_run import EXT,CODE
from .tube_benchmark import tube
from .vtk_loader import MMHG_TO_PA,build_xpbd_mesh
from .project_paths import dataset_root
import yaml


def static_sweep(reference):
    backend=reference.backend;free=reference.free;u=np.zeros(len(free));full=np.zeros_like(backend.rest);direction=full.copy();history=[]
    for pressure in (1.,2.5,5.,7.5,10.):
        def equation(value):
            full.ravel()[free]=value;_,g,j=backend.evaluate(full,pressure*MMHG_TO_PA)
            from .xpbd_solver import _add_pressure_forces
            external=np.zeros_like(full);_add_pressure_forces(backend.rest+full,backend.faces,pressure*MMHG_TO_PA,-1.,external)
            residual=g.ravel()[free].copy();norm=float(np.linalg.norm(residual)/max(np.linalg.norm(external.ravel()[free]),1e-30));return residual,norm,j
        for iteration in range(30):
            residual,norm,j=equation(u)
            if (norm<=1e-6 or np.linalg.norm(residual)<=1e-11) and np.isfinite(j).all() and j.min()>0:break
            def action(v):direction.ravel()[free]=v;return backend.tangent(direction).ravel()[free]
            delta,info=gmres(LinearOperator(reference.matrix.shape,matvec=action,dtype=float),-residual,M=reference.pre,rtol=1e-3,atol=0,restart=50,maxiter=15)
            if info:raise RuntimeError('Static mesh-reference GMRES failed')
            fraction=1.
            while fraction>=1/4096:
                trial=u+fraction*delta;_,new_norm,new_j=equation(trial)
                if new_norm<norm and np.isfinite(new_j).all() and new_j.min()>0:break
                fraction*=.5
            if fraction<1/4096:raise RuntimeError('Static mesh-reference line search failed')
            u=trial
        else:raise RuntimeError('Static mesh-reference Newton failed')
        history.append({'pressure_mmhg':pressure,'relative_force_residual':norm,'minimum_jacobian':float(j.min()),'newton_iterations':iteration})
    full.ravel()[free]=u
    # Independent, non-fused implementation checks the accepted solution once.
    from .nonlinear_reduced import full_energy_gradient
    from .xpbd_solver import _add_pressure_forces
    _,internal,jac=full_energy_gradient(backend.rest,backend.tets,backend.rest+full,206000.,.45)
    external=np.zeros_like(full);_add_pressure_forces(backend.rest+full,backend.faces,10*MMHG_TO_PA,-1.,external)
    independent=float(np.linalg.norm((internal-external).ravel()[free])/np.linalg.norm(external.ravel()[free]))
    if independent>2e-6:raise RuntimeError('Independent static residual check failed')
    return full.copy(),history,independent


def main():
    p=argparse.ArgumentParser();p.add_argument('--geometry',choices=('tube','patient52'),default='tube');a=p.parse_args();EXT.mkdir(exist_ok=True)
    if a.geometry=='tube':
        rest,tets,_,faces,_=tube(sectors=8,layers=4);fixed=np.isclose(np.abs(rest[:,2]),.015);faces=faces[:,[0,2,1]];maxlevel=4
    else:
        root=dataset_root(CODE/'config.yaml',yaml.safe_load((CODE/'config.yaml').read_text(encoding='utf-8')));mesh=build_xpbd_mesh(root,52)
        rest,tets,faces,fixed=mesh.rest_points_m,mesh.tets,mesh.pressure_triangles,mesh.fixed_mask;maxlevel=1
    path=EXT/(a.geometry+'_full_FEM_mesh_convergence.json');rows=[];previous=None;last_error=None;started=time.perf_counter()
    for level in range(maxlevel+1):
        if level:rest,tets,faces,fixed,edges=refine(rest,tets,faces,fixed)
        now=time.perf_counter();ref=FullReference(rest,tets,faces,fixed,dt=1.,preconditioner='amg' if len(rest)>50000 else 'lu')
        field,history,independent=static_sweep(ref);mass=ref.mass;ref.close()
        row={'level':level,'nodes':len(rest),'elements':len(tets),'wall_seconds':time.perf_counter()-now,'history':history,'independent_force_residual':independent,'volume_m3':float(ref.backend.vol.sum())}
        if previous is not None:
            prolonged=np.vstack((previous,previous[edges].mean(axis=1)));delta=field-prolonged
            error=float(np.sqrt(np.sum(mass[:,None]*delta**2)/np.sum(mass[:,None]*field**2)))
            row['relative_mass_weighted_L2_change']=error;row['maximum_nodal_change_mm']=float(np.linalg.norm(delta,axis=1).max()*1000)
            row['change_decreased']=last_error is None or error<last_error;last_error=error
        rows.append(row);print(json.dumps(row),flush=True)
        np.savez_compressed(EXT/f'{a.geometry}_mesh_level{level}.npz',rest=rest,tets=tets,faces=faces,fixed=fixed,displacement=field,mass=mass)
        result={'geometry':a.geometry,'state':'running','cases':rows,'physics':'3D_StVK_current_area_pressure_10mmHg_zero_initial_stress','same_polyhedral_domain':True,
            'pressure_area_and_original_end_boundary_preserved':True,'implementation_sha256':engine_digest(),'clinical_validation':False}
        path.write_text(json.dumps(result,indent=2),encoding='utf-8');previous=field
        del ref
        if a.geometry=='tube' and level>=2 and row['change_decreased'] and last_error<=.01:break
    result.update(state='complete',elapsed_wall_seconds=time.perf_counter()-started,
        consecutive_mesh_change_below_1pct=last_error is not None and last_error<=.01,
        asymptotic_convergence_claimed=False,
        decreasing_refinement_trend_observed=len(rows)>=3 and all(r.get('change_decreased',True) for r in rows),
        patient_mesh_two_level_sensitivity_only=a.geometry=='patient52')
    path.write_text(json.dumps(result,indent=2),encoding='utf-8')


if __name__=='__main__':main()
