"""Separate PULSE model mismatch from old XPBD solver error on the SAME tets.

This reference uses reference-area incremental pressure, no prestress. It is not
declared equivalent to the original ANSYS prestressed model.
"""
from pathlib import Path
from time import perf_counter
import json
import argparse
import numpy as np
import yaml
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve
from .verified_linear import prepare,residual
from .vtk_loader import build_xpbd_mesh,result_path,read_unstructured_grid,grid_points_m
from .xpbd_solver import _add_pressure_forces
from .project_paths import dataset_root
from .section_metrics import mesh_plane_areas


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--patient',type=int,default=None)
    parser.add_argument('--element',choices=('tet','wedge'),default='tet')
    args=parser.parse_args()
    root=Path(__file__).resolve().parents[2]; cfg_path=root/'02_분석코드'/'config.yaml'
    if args.patient is None:
        profile=json.loads((root/'03_분석결과'/'09_verified_upgrade'/'population_profile.json').read_text(encoding='utf-8'))
        args.patient=profile['representative_patient_id']
    cfg=yaml.safe_load(cfg_path.read_text(encoding='utf-8')); data=dataset_root(cfg_path,cfg)
    mesh=build_xpbd_mesh(data,args.patient); fixed=np.repeat(mesh.fixed_mask[:,None],3,axis=1);fixed[:,2]=True
    if args.element=='wedge':
        from .wedge_reference import prepare_wedges
        system=prepare_wedges(mesh.rest_points_m,mesh.wedges,206000,.45,1000,fixed)
    else:system=prepare(mesh.rest_points_m,mesh.tets,206000,.45,1000,fixed)
    f=np.zeros_like(mesh.rest_points_m)
    _add_pressure_forces(mesh.rest_points_m,mesh.pressure_triangles,10*133.322368,-1.,f)
    free=np.flatnonzero(system.free);remap=np.full(mesh.rest_points_m.size,-1,dtype=int);remap[free]=np.arange(len(free))
    # Discard constrained z columns before assembly. Fixed entries remain zero.
    select=np.flatnonzero(np.arange(system.dofs.shape[1])%3!=2);a=system.rows[:,:,select];dofs=remap[system.dofs[:,select]]
    ke=np.einsum('nci,ncj->nij',a,a)
    ii=np.broadcast_to(dofs[:,:,None],ke.shape).ravel();jj=np.broadcast_to(dofs[:,None,:],ke.shape).ravel()
    use=(ii>=0)&(jj>=0)
    k=coo_matrix((ke.ravel()[use],(ii[use],jj[use])),shape=(len(free),len(free))).tocsr()
    print('Assembled',len(free),'free DOFs',k.nnz,'entries',flush=True)
    started=perf_counter();u=np.zeros(mesh.rest_points_m.size);u[free]=spsolve(k,f.ravel()[free]);u=u.reshape(-1,3)
    ref=grid_points_m(read_unstructured_grid(result_path(data,args.patient,206,20)))-mesh.rest_points_m
    old_path=root/'03_분석결과'/'02_4.1-4.3_단일예제'/f'patient_{args.patient:02d}'/f'XPBD_PATIENT_{args.patient:02d}_MODULUS_206_PRESSURE_20.vtk'
    old=grid_points_m(read_unstructured_grid(old_path))-mesh.rest_points_m
    def rmse(a,b):return float(np.linalg.norm(a-b)/np.linalg.norm(b))
    # Diagnostic alternatives, never a fitted replacement of the physical load.
    best_scale=float(np.sum(u*ref)/np.sum(u*u))
    result={'patient_id':args.patient,'condition':'206kPa_20mmHg','reference':'same_linear_tets_reference_area_incremental_no_prestress',
        'free_dofs':len(free),'solve_seconds':perf_counter()-started,
        'reference_force_residual':residual(system,u,f),
        'same_tet_reference_vs_PULSE_relative_rmse':rmse(u,ref),
        'old_xpbd_vs_same_tet_reference_relative_rmse':rmse(old,u),
        'old_xpbd_force_residual_under_new_reference_assumptions':residual(system,old,f),
        'old_xpbd_vs_PULSE_relative_rmse':rmse(old,ref),
        'reference_matches_original_prestress':False,
        'element_type':args.element,'geometric_nonlinearity_implemented':False,
        'load_sensitivity':{'incremental_pressure_mmhg':10,'total_pressure_mmhg':20,
            'total_pressure_no_prestress_vs_PULSE_relative_rmse':rmse(2*u,ref),
            'diagnostic_best_displacement_scale':best_scale,
            'diagnostic_best_scale_relative_rmse':rmse(best_scale*u,ref),
            'scale_applied_to_solver':False,'pressure_convention_equivalence_established':False},
        'section_metrics':mesh_plane_areas(mesh,mesh.rest_points_m+old,mesh.rest_points_m+ref)}
    out=root/'03_분석결과'/'09_verified_upgrade';out.mkdir(parents=True,exist_ok=True)
    suffix='' if args.element=='tet' else '_wedge'
    np.savez_compressed(out/f'patient_{args.patient:02d}{suffix}_same_tet_reference.npz',rest=mesh.rest_points_m,displacement=u)
    (out/f'patient_{args.patient:02d}{suffix}_reference_audit.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
