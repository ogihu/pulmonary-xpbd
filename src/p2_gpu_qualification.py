"""Optional GPU qualification; never silently changes the active spatial study."""
import hashlib,json,time
from pathlib import Path
import numpy as np
from .balanced_tube_mesh import mesh
from .p2_fem import QuadraticStVK
from .p2_dynamic import QuadraticDynamic
from .p2_gpu_tangent import GPUQuadraticTangent
from .p2_spatial_campaign import NEW


def digest():
    root=Path(__file__).parent
    files=('p2_gpu_tangent.py','p2_gpu_qualification.py','gpu_cuda_runtime.py','p2_dynamic.py','p2_fem.py','p2_solver_backend.py',
           'p2_gpu_cycle_audit.py','p2_reference.py','p2_elements.py','low_memory_preconditioner.py','patient_reduced.py','vtk_loader.py')
    return hashlib.sha256(b''.join((root/p).read_bytes() for p in files)).hexdigest()


def run():
    NEW.mkdir(exist_ok=True);path=NEW/'P2_GPU_qualification.json'
    result={'state':'running','passed':False,'implementation_sha256':digest(),'unity_runtime_backend_changed':False,
            'timing_condition':'concurrent_patient_spatial_reference; CPU/GPU operator microbenchmark',
            'full_FEM_speedup_claimed':False,'Unity_speedup_claimed':False}
    def save():path.write_text(json.dumps(result,indent=2),encoding='utf-8')
    save();b=QuadraticStVK(*mesh(8,2,24));rng=np.random.default_rng(246)
    direction=rng.normal(size=b.rest.shape)*1e-5
    cpu_times=[];gpu_times=[];errors=[];finite_difference_errors=[];gpu=GPUQuadraticTangent(b)
    try:
        for index,pressure in enumerate((0.,200.,1000.,333.)):
            deformation=b.rest@np.array([[.02,.002,0],[.001,.015,.001],[0,0,-.005]])*(index+1)/4
            deformation+=rng.normal(size=b.rest.shape)*(index+1)*2e-7
            b.evaluate(deformation,pressure)
            started=time.perf_counter();exact=b.tangent(direction).copy();cpu_times.append(time.perf_counter()-started)
            started=time.perf_counter();value=gpu(direction);gpu_times.append(time.perf_counter()-started)
            error=float(np.linalg.norm(value-exact)/np.linalg.norm(exact));errors.append(error)
            if error>1e-10:raise RuntimeError(f'GPU P2 tangent mismatch: {error}')
            epsilon=1e-4
            plus=b.evaluate(deformation+epsilon*direction,pressure)[1].copy()
            minus=b.evaluate(deformation-epsilon*direction,pressure)[1].copy()
            finite=(plus-minus)/(2*epsilon)
            fd_error=float(np.linalg.norm(value-finite)/np.linalg.norm(finite));finite_difference_errors.append(fd_error)
            if fd_error>1e-5:raise RuntimeError(f'GPU tangent disagrees with finite-difference force: {fd_error}')
            b.evaluate(deformation,pressure)
        # Warm state timing still includes host direction transfer and result download.
        warm=[]
        for _ in range(5):
            started=time.perf_counter();gpu(direction);warm.append(time.perf_counter()-started)
        result.update(tangent_relative_L2_errors=errors,cpu_tangent_seconds=cpu_times,
                      finite_difference_force_relative_L2_errors=finite_difference_errors,
                      gpu_state_update_and_tangent_seconds=gpu_times,gpu_warm_tangent_seconds=warm,
                      median_warm_operator_ratio=float(np.median(cpu_times)/np.median(warm)),
                      elements=len(b.cells),nodes=len(b.rest))
    finally:gpu.close()
    del b,gpu
    dynamic=[]
    for hz in (240,480,960):
        args=mesh(1,1,2);cpu=QuadraticDynamic(*args,dt=1/hz);accelerated=QuadraticDynamic(*args,dt=1/hz)
        gpu=GPUQuadraticTangent(accelerated.backend);accelerated.backend.tangent=gpu
        try:
            errors=[]
            for pressure in (200.,700.,300.,0.):
                cpu.advance(pressure);accelerated.advance(pressure)
                error=float(np.linalg.norm(cpu.u-accelerated.u)/max(np.linalg.norm(cpu.u),1e-30));errors.append(error)
                if error>1e-7:raise RuntimeError(f'CPU/GPU dynamic step mismatch: {error}')
            dynamic.append({'rate_hz':hz,'relative_displacement_errors':errors,'passed':True})
        finally:gpu.close()
    result.update(state='complete',passed=True,dynamic_checks=dynamic,qualified_offline_selection_permitted=True)
    if digest()!=result['implementation_sha256']:raise RuntimeError('GPU qualification source changed')
    save();return result


if __name__=='__main__':
    try:print(json.dumps(run()),flush=True)
    except Exception as exc:
        path=NEW/'P2_GPU_qualification.json';result=json.loads(path.read_text(encoding='utf-8')) if path.exists() else {}
        result.update(state='failed',passed=False,error=str(exc));path.write_text(json.dumps(result,indent=2),encoding='utf-8');raise
