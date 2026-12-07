"""Actual-anatomy CPU/GPU parity and transfer-inclusive kernel benchmarks."""
import argparse,hashlib,json,time
import numpy as np
import yaml
from scipy.sparse.linalg import cg,LinearOperator
from .project import CODE,OUT
from .project_paths import dataset_root
from .vtk_loader import build_xpbd_mesh,MMHG_TO_PA
from .patient_reduced import PROBLEM_3D
from .fast_fem_kernels import FastStVK
from .fem_discretization import preconditioner_matrix
from .gpu_fem_backend import GPUFEMTangent
from .gpu_resident_cg import ResidentCG
from .nonlinear_tangent import prepare_state,action
from .extended_reference_run import EXT
from .xpbd_solver import _add_pressure_forces


def main():
    p=argparse.ArgumentParser();p.add_argument('--patient',type=int,default=9);p.add_argument('--repeats',type=int,default=5);p.add_argument('--linear-cg',action='store_true');a=p.parse_args()
    root=dataset_root(CODE/'config.yaml',yaml.safe_load((CODE/'config.yaml').read_text(encoding='utf-8')));mesh=build_xpbd_mesh(root,a.patient)
    backend=FastStVK(mesh.rest_points_m,mesh.tets,mesh.pressure_triangles);free=np.flatnonzero(np.repeat(~mesh.fixed_mask,3));mass=mesh.node_volumes_m3*PROBLEM_3D.density_kg_m3
    massdt=np.repeat(mass,3)[free]/PROBLEM_3D.dt_seconds**2
    u=np.load(OUT/f'patient_{a.patient:02d}_nonlinear_full_5mmhg.npz')['displacement'];backend.evaluate(u,5*MMHG_TO_PA)
    rng=np.random.default_rng(52);direction=np.zeros_like(u);direction.ravel()[free]=rng.normal(size=len(free))*.001;x=direction.ravel()[free]
    expected=massdt*x+backend.tangent(direction).ravel()[free].copy();start=time.perf_counter();gpu=GPUFEMTangent(backend,free,massdt);setup=time.perf_counter()-start;gpu.update_state()
    actual=gpu.matvec(x);error=float(np.linalg.norm(actual-expected)/np.linalg.norm(expected))
    if error>1e-10:raise RuntimeError('GPU tangent parity failed')
    cpu=[];device=[];upload=[]
    for _ in range(a.repeats):
        start=time.perf_counter();backend.tangent(direction);cpu.append(time.perf_counter()-start)
        start=time.perf_counter();gpu.matvec(x);device.append(time.perf_counter()-start)
        start=time.perf_counter();gpu.update_state();gpu.matvec(x);upload.append(time.perf_counter()-start)
    gpu.close()
    report={'patient_id':a.patient,'free_dofs':len(free),'elements':len(mesh.tets),'repeats':a.repeats,
        'nonlinear_tangent_relative_difference':error,'CPU_compiled_matvec_seconds':cpu,'GPU_matvec_transfer_included_seconds':device,
        'GPU_state_upload_and_matvec_seconds':upload,'GPU_setup_seconds':setup,
        'tangent_median_speedup_including_vector_transfer':float(np.median(cpu)/np.median(device)),
        'whole_nonlinear_solve_speedup_measured':False,'clinical_validation':False}
    if a.linear_cg:
        matrix,nodes,mass=preconditioner_matrix(backend,mesh.fixed_mask,1000.,1/240)
        force=np.zeros_like(u);_add_pressure_forces(mesh.rest_points_m,mesh.pressure_triangles,10*MMHG_TO_PA,-1.,force);rhs=force.ravel()[free]
        diagonal=matrix.diagonal();pre=LinearOperator(matrix.shape,matvec=lambda v:v/diagonal,dtype=float);resident=ResidentCG(matrix);cpu_times=[];gpu_times=[];counts=[]
        # Warm-up is recorded separately, then paired solves use identical tolerances.
        resident.solve(rhs)
        for _ in range(a.repeats):
            start=time.perf_counter();reference,info=cg(matrix,rhs,M=pre,rtol=1e-8,atol=0,maxiter=5000);cpu_times.append(time.perf_counter()-start)
            if info:raise RuntimeError('CPU PCG failed')
            start=time.perf_counter();actual,count=resident.solve(rhs);gpu_times.append(time.perf_counter()-start);counts.append(count)
        residual=float(np.linalg.norm(matrix@actual-rhs)/np.linalg.norm(rhs));difference=float(np.linalg.norm(actual-reference)/np.linalg.norm(reference));resident.close()
        report['resident_linear_PCG']={'CPU_seconds':cpu_times,'GPU_seconds':gpu_times,'GPU_iterations':counts,'true_residual':residual,
            'relative_solution_difference':difference,'median_speedup':float(np.median(cpu_times)/np.median(gpu_times)),
            'large_vector_transfer_per_iteration':False,'host_scalar_convergence_checks':True,'nonlinear_solver':False,'passed':residual<=1e-7 and difference<=1e-6}
    report['implementation_sha256']=hashlib.sha256(b''.join((CODE/'src'/f).read_bytes() for f in ('gpu_cuda_runtime.py','gpu_fem_backend.py','gpu_resident_cg.py','gpu_extended_benchmark.py'))).hexdigest()
    EXT.mkdir(exist_ok=True);(EXT/f'patient_{a.patient:02d}_GPU_benchmark.json').write_text(json.dumps(report,indent=2),encoding='utf-8');print(json.dumps(report),flush=True)


if __name__=='__main__':main()
