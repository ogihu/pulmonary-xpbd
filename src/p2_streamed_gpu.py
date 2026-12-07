"""Experimental bounded-memory FP64 tangent using the existing CUDA kernels.

CPU residual, mass, Newton and force tolerances are unchanged. Element state is
streamed in chunks rather than duplicated for the whole patient on the GPU.
"""
import ctypes as c
import hashlib
import json
import time
import shutil
from pathlib import Path
import numpy as np
from .gpu_cuda_runtime import CUDA
from .p2_gpu_recomputed_state import source as kernel_source
from .p2_gpu_amg import SOURCE as AMG_SOURCE,GPUVCycle,GPUAuxiliarySpace


def digest():
    root=Path(__file__).parent
    files=('p2_streamed_gpu.py','p2_gpu_tangent.py','gpu_cuda_runtime.py',
           'p2_fem.py','p2_dynamic.py','p2_reference.py','low_memory_preconditioner.py',
           'p2_chunked_state.py','p2_inertial_preconditioner.py',
           'p2_gpu_recomputed_state.py','p2_block_preconditioner.py','p2_p_multigrid.py',
           'p2_gpu_amg.py')
    return hashlib.sha256(b''.join((root/name).read_bytes() for name in files)).hexdigest()


MASS_SOURCE=r'''
extern "C" __global__ void consistent_mass(int ne,const int* cells,const double* volume,const double* local,double density,const double* value,double* out){
 int e=blockIdx.x*blockDim.x+threadIdx.x;if(e>=ne)return;
 int nodes[10];for(int n=0;n<10;n++)nodes[n]=cells[10*e+n];
 double scale=density*volume[e];
 for(int i=0;i<10;i++)for(int a=0;a<3;a++){double v=0;for(int j=0;j<10;j++)v+=local[10*i+j]*value[3*nodes[j]+a];atomicAdd(out+3*nodes[i]+a,scale*v);}
}
'''


class StreamedTangent:
    def __init__(self,backend,chunk_elements=16384):
        if chunk_elements<1:raise ValueError('Chunk size must be positive')
        self.cpu=backend;self.chunk=min(chunk_elements,len(backend.cells));self.cuda=None
        try:
            self.cuda=CUDA(kernel_source()+MASS_SOURCE+AMG_SOURCE);d=self.cuda;b=backend;nq=len(b.weights)
            def allocate(size):
                pointer=c.c_uint64();d.check(d.alloc(c.byref(pointer),size));d.buffers.append(pointer)
                return pointer
            # Element geometry is constant, so it is uploaded once per chunk;
            # per-quadrature F/S state is still recomputed and never stored.
            self.chunks=[]
            for start in range(0,len(b.cells),self.chunk):
                stop=min(start+self.chunk,len(b.cells))
                self.chunks.append((stop-start,d.upload(b.cells[start:stop].astype(np.int32)),
                    d.upload(b.gl[start:stop]),d.upload(b.volume[start:stop])))
            self.f=allocate(b.rest.nbytes);self.s=allocate(8)
            self.derivatives=d.upload(b.derivatives);self.weights=d.upload(b.weights)
            self.direction=allocate(b.rest.nbytes);self.output=allocate(b.rest.nbytes)
            self.points=allocate(b.rest.nbytes)
            self.faces=d.upload(b.faces.astype(np.int32));self.fd=d.upload(b.face_derivatives)
            self.fn=d.upload(b.face_n);self.fw=d.upload(b.face_weights)
            self.local=d.upload(b.n.T@(b.weights[:,None]*b.n))
            self.estimated_device_bytes=(len(b.cells)*(40+96+8)+4*b.rest.nbytes+8+
                b.derivatives.nbytes+b.weights.nbytes+b.faces.size*4+b.face_derivatives.nbytes+
                b.face_n.nbytes+b.face_weights.nbytes+800)
        except BaseException:
            self.close();raise

    def mass(self,value,density=1000.):
        b=self.cpu;d=self.cuda
        if d is None:raise RuntimeError('Streamed tangent is closed')
        value=np.asarray(value,dtype=np.float64)
        if value.shape!=b.rest.shape:raise ValueError('Incorrect mass direction shape')
        d.copy(self.direction,value);d.check(d.memset(self.output,0,b.rest.nbytes))
        for count,cells,_,volume in self.chunks:
            d.call('consistent_mass',count,c.c_int(count),cells,volume,self.local,
                c.c_double(density),self.direction,self.output)
        return d.download(self.output,b.rest.size).reshape(b.rest.shape)

    def __call__(self,direction):
        b=self.cpu;d=self.cuda
        if d is None:raise RuntimeError('Streamed tangent is closed')
        if not b.ready:raise RuntimeError('Evaluate before tangent')
        direction=np.asarray(direction,dtype=np.float64)
        if direction.shape!=b.rest.shape:raise ValueError('Incorrect tangent direction shape')
        d.copy(self.direction,direction);d.check(d.memset(self.output,0,b.rest.nbytes))
        d.copy(self.f,b.u)
        nq=len(b.weights)
        for count,cells,gl,volume in self.chunks:
            d.call('quadratic_volume',count*nq,c.c_int(count),c.c_int(nq),cells,gl,
                self.derivatives,self.weights,volume,self.f,self.s,self.direction,
                c.c_double(b.mu),c.c_double(b.lam),self.output)
        if len(b.faces):
            d.copy(self.points,b.rest+b.u);nq=len(b.face_weights)
            d.call('quadratic_pressure',len(b.faces)*nq,c.c_int(len(b.faces)),c.c_int(nq),
                self.faces,self.points,self.direction,self.fd,self.fn,self.fw,
                c.c_double(b.pressure),self.output)
        return d.download(self.output,b.rest.size).reshape(b.rest.shape)

    def close(self):
        if self.cuda is not None:self.cuda.close();self.cuda=None


def install(reference,accelerator,release_host=False):
    reference.backend.tangent=accelerator;reference.backend.mass_action=accelerator.mass
    pre=getattr(reference,'preconditioner',None)
    if hasattr(pre,'hierarchy'):
        from scipy.sparse.linalg import LinearOperator
        accelerator.vcycle=GPUVCycle(accelerator.cuda,pre.hierarchy);pre.coarse=accelerator.vcycle
        accelerator.auxiliary=GPUAuxiliarySpace(accelerator.cuda,pre,accelerator.vcycle)
        reference.pre=LinearOperator(pre.shape,matvec=accelerator.auxiliary.apply,dtype=float)
        if release_host:
            accelerator.vcycle.release_host_levels();pre.inverse=None


def attach(reference):
    from .p2_spatial_campaign import NEW
    receipt=json.loads((NEW/'P2_streamed_GPU_qualification.json').read_text())
    if receipt.get('passed') is not True or receipt.get('implementation_sha256')!=digest():
        raise RuntimeError('Streamed GPU qualification is missing or stale')
    accelerator=StreamedTangent(reference.backend)
    try:install(reference,accelerator,release_host=True)
    except BaseException:
        accelerator.close();raise
    reference.solver_backend=('FP64_streamed_GPU_P2_tangent_mass_and_Chebyshev_AMG_CPU_residual_and_GMRES_experimental'
        if hasattr(accelerator,'vcycle') else 'FP64_streamed_GPU_P2_tangent_and_mass_CPU_residual_and_GMRES_experimental')
    return accelerator


def run():
    from .p2_dynamic import QuadraticDynamic,CachedConsistentMass
    from .p2_fem import QuadraticStVK
    from .p2_chunked_state import ChunkedQuadraticStVK
    from .p2_p_multigrid import dynamic_reference
    from .balanced_tube_mesh import mesh
    from .p2_spatial_campaign import NEW
    path=NEW/'P2_streamed_GPU_qualification.json'
    if path.exists():
        history=NEW/'streamed_GPU_qualification_history';history.mkdir(exist_ok=True)
        shutil.copy2(path,history/f'{time.time_ns()}.json')
    result={'state':'running','passed':False,'implementation_sha256':digest(),
        'scope':'small_problem_operator_and_dynamic_agreement_only',
        'patient_time_convergence_passed':False,'Unity_backend_changed':False}
    def save():path.write_text(json.dumps(result,indent=2),encoding='utf-8')
    save()
    try:
        args=mesh(4,2,8);baseline=QuadraticStVK(*args)
        b=ChunkedQuadraticStVK(*args,chunk_elements=31);rng=np.random.default_rng(1625)
        direction=rng.normal(size=b.rest.shape)*1e-5
        gpu=StreamedTangent(b,chunk_elements=31);checks=[]
        try:
            for pressure in (0.,200.,1000.,333.):
                deformation=b.rest@np.diag([.02,.015,-.005])
                b.evaluate(deformation,pressure);baseline.evaluate(deformation,pressure)
                expected=baseline.tangent(direction).copy()
                force_error=float(np.linalg.norm(b.g-baseline.g)/max(np.linalg.norm(baseline.g),1e-30))
                if force_error>1e-10:raise RuntimeError('Chunked force disagrees with baseline')
                started=time.perf_counter();actual=gpu(direction);seconds=time.perf_counter()-started
                error=float(np.linalg.norm(actual-expected)/np.linalg.norm(expected))
                epsilon=1e-4
                plus=b.evaluate(deformation+epsilon*direction,pressure)[1].copy()
                minus=b.evaluate(deformation-epsilon*direction,pressure)[1].copy()
                finite=(plus-minus)/(2*epsilon)
                fd=float(np.linalg.norm(actual-finite)/np.linalg.norm(finite))
                if error>1e-10 or fd>1e-5:raise RuntimeError('Streamed tangent qualification failed')
                checks.append(dict(pressure_pa=pressure,relative_L2=error,force_relative_L2=force_error,finite_difference_relative_L2=fd,seconds=seconds))
            expected=CachedConsistentMass(b)(direction);actual=gpu.mass(direction)
            mass_check=dict(relative_L2=float(np.linalg.norm(actual-expected)/np.linalg.norm(expected)))
            if mass_check['relative_L2']>1e-12:raise RuntimeError('GPU consistent mass disagrees with CPU')
        finally:gpu.close()
        # Exercise the actual AMG coarse branch, not only small coarse LU.
        from scipy.sparse.linalg import LinearOperator,gmres
        branch=dynamic_reference(*mesh(6,3,32));gpu=StreamedTangent(branch.backend)
        try:
            ml=branch.preconditioner.hierarchy;cpu_cycle=ml.aspreconditioner().matvec
            auxiliary_probes=[np.random.default_rng(seed).normal(size=branch.shape[0]) for seed in (7,11)]
            auxiliary_expected=[branch.preconditioner.apply(probe) for probe in auxiliary_probes]
            install(branch,gpu);vcycle_checks=[];auxiliary_checks=[]
            for probe,expected in zip(auxiliary_probes,auxiliary_expected):
                actual=branch.pre.matvec(probe)
                error=float(np.linalg.norm(actual-expected)/np.linalg.norm(expected))
                auxiliary_checks.append(dict(relative_L2=error))
                if error>1e-12:raise RuntimeError(f'GPU auxiliary-space preconditioner disagrees with CPU: {error}')
            for minimum_rows in (5000,1):
                candidate_cycle=gpu.vcycle if minimum_rows==5000 else GPUVCycle(gpu.cuda,ml,minimum_rows=minimum_rows)
                for seed in (3,5):
                    probe=np.random.default_rng(seed).normal(size=ml.levels[0].A.shape[0])
                    expected=cpu_cycle(probe);actual=candidate_cycle(probe)
                    error=float(np.linalg.norm(actual-expected)/np.linalg.norm(expected))
                    vcycle_checks.append(dict(minimum_rows=minimum_rows,GPU_levels=candidate_cycle.tail,
                        AMG_levels=len(ml.levels),relative_L2=error))
                    if error>1e-12:raise RuntimeError(f'GPU V-cycle disagrees with PyAMG: {error}')
            gpu.vcycle.release_host_levels()
            branch.backend.evaluate(np.zeros_like(branch.full),0.)
            exact=np.random.default_rng(271).normal(size=len(branch.free))*1e-6
            def action(value):
                direction=np.zeros_like(branch.full);direction.ravel()[branch.free]=value
                return (branch.backend.tangent(direction)+branch.backend.mass_action(direction)/branch.dt**2).ravel()[branch.free].copy()
            rhs=action(exact);started=time.perf_counter()
            answer,info=gmres(LinearOperator(branch.shape,matvec=action,dtype=float),rhs,
                M=branch.pre,rtol=1e-10,atol=0.,restart=50,maxiter=20)
            error=float(np.linalg.norm(answer-exact)/np.linalg.norm(exact))
            residual=float(np.linalg.norm(action(answer)-rhs)/np.linalg.norm(rhs))
            if info or error>1e-7 or residual>1e-9:raise RuntimeError('AMG branch known-solution test failed')
            branch_check=dict(relative_L2=error,relative_residual=residual,seconds=time.perf_counter()-started,
                coarse_nodes=len(branch.preconditioner.coarse_nodes),AMG_used=hasattr(branch.preconditioner,'hierarchy'))
            if not branch_check['AMG_used']:raise RuntimeError('AMG branch was not exercised')
        finally:gpu.close()
        result.update(operator_checks=checks,GPU_consistent_mass=mass_check,GPU_Vcycle_parity=vcycle_checks,
            GPU_auxiliary_space_parity=auxiliary_checks,phase='small_dynamic_checks');save()
        dynamic=[]
        for hz in (240,480,960):
            original=QuadraticDynamic(*mesh(1,1,2),dt=1/hz)
            candidate=dynamic_reference(*mesh(1,1,2),dt=1/hz)
            gpu=StreamedTangent(candidate.backend,chunk_elements=7)
            errors=[]
            try:
                install(candidate,gpu)
                for pressure in (200.,700.,300.,0.):
                    original.advance(pressure,force_rtol=1e-9,force_atol_N=1e-13)
                    metrics=candidate.advance(pressure,force_rtol=1e-9,force_atol_N=1e-13)
                    error=float(np.linalg.norm(candidate.u-original.u)/max(np.linalg.norm(original.u),1e-30))
                    if error>1e-7:raise RuntimeError('Streamed dynamic qualification failed')
                    errors.append(error)
            finally:gpu.close()
            dynamic.append(dict(rate_hz=hz,errors=errors,final_metrics=metrics))
            result.update(dynamic_checks=dynamic,phase='large_problem_checks');save()
        block_args=mesh(4,2,12)
        original=QuadraticDynamic(*block_args);candidate=dynamic_reference(*block_args)
        gpu=StreamedTangent(candidate.backend);block_checks=[]
        try:
            install(candidate,gpu)
            for pressure in (27.7754933333333,100.,0.):
                original_metrics=original.advance(pressure,force_rtol=1e-10,force_atol_N=1e-14)
                metrics=candidate.advance(pressure,force_rtol=1e-10,force_atol_N=1e-14)
                error=float(np.linalg.norm(candidate.u-original.u)/max(np.linalg.norm(original.u),1e-30))
                block_checks.append(dict(pressure_pa=pressure,relative_L2=error,metrics=metrics,baseline_metrics=original_metrics))
                result.update(large_problem_AMG_checks=block_checks);save()
                if error>1e-7:raise RuntimeError(f'Inertial AMG dynamics disagree with FEM: {error}')
        finally:gpu.close()
        if digest()!=result['implementation_sha256']:raise RuntimeError('Source changed during qualification')
        result.update(state='complete',passed=True,operator_checks=checks,dynamic_checks=dynamic,
            large_problem_AMG_checks=block_checks,block_preconditioner_qualified=False,
            AMG_branch_known_solution=branch_check,GPU_consistent_mass=mass_check,GPU_Vcycle_parity=vcycle_checks,
            GPU_auxiliary_space_parity=auxiliary_checks,AMG_smoother='Chebyshev_degree3',
            large_problem_qualification_force_rtol=1e-10,large_problem_qualification_force_atol_N=1e-14,
            GPU_state_recomputed_from_displacement=True,preconditioner='P2_diagonal_plus_P1_auxiliary_space')
    except BaseException as exc:
        result.update(state='failed',error=str(exc));raise
    finally:save()
    return result


if __name__=='__main__':print(json.dumps(run()),flush=True)
