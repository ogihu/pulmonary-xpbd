"""Experimental GPU AMG preconditioner; equation and GMRES tolerances unchanged."""
import ctypes as c
import hashlib,json,time
from pathlib import Path
import numpy as np
from scipy.sparse.linalg import LinearOperator
from .gpu_cuda_runtime import CUDA
from .gpu_amg import GPUAMG,SOURCE as AMG_SOURCE
from .gpu_resident_cg import SOURCE as VECTOR_SOURCE


def digest():
    root=Path(__file__).parent
    names=('gpu_preconditioner_probe.py','gpu_amg.py','gpu_cuda_runtime.py','gpu_resident_cg.py',
        'p2_dynamic.py','p2_gpu_tangent.py','p2_reference.py','low_memory_preconditioner.py')
    return hashlib.sha256(b''.join((root/name).read_bytes() for name in names)).hexdigest()


class GPUPreconditioner:
    def __init__(self,hierarchy):
        self.driver=c.WinDLL('nvcuda.dll');self.driver.cuCtxGetCurrent.argtypes=[c.POINTER(c.c_void_p)]
        self.driver.cuCtxSetCurrent.argtypes=[c.c_void_p];self.cuda=None
        previous=c.c_void_p();CUDA.check(self.driver.cuCtxGetCurrent(c.byref(previous)))
        try:
            self.cuda=CUDA(VECTOR_SOURCE+AMG_SOURCE);self.hierarchy=hierarchy
            self.multigrid=GPUAMG(self.cuda,hierarchy);self.n=hierarchy.levels[0].A.shape[0]
            self.r=self.cuda.upload(np.zeros(self.n));self.z=self.cuda.upload(np.zeros(self.n))
        except BaseException:
            if self.cuda:self.cuda.close();self.cuda=None
            raise
        finally:CUDA.check(self.driver.cuCtxSetCurrent(previous))
    def __call__(self,value):
        previous=c.c_void_p();CUDA.check(self.driver.cuCtxGetCurrent(c.byref(previous)))
        try:
            CUDA.check(self.driver.cuCtxSetCurrent(self.cuda.context));self.cuda.copy(self.r,np.asarray(value,dtype=float))
            self.multigrid.apply(self.r,self.z);return self.cuda.download(self.z,self.n)
        finally:CUDA.check(self.driver.cuCtxSetCurrent(previous))
    def cpu_mirror(self,value,index=0):
        level=self.hierarchy.levels[index];a=level.A.tocsr()
        if index==len(self.hierarchy.levels)-1:return np.linalg.inv(a.toarray())@value
        diagonal=a.diagonal();omega=1.3/float(np.max(np.asarray(abs(a).sum(axis=1)).ravel()/diagonal))
        x=np.zeros_like(value)
        for _ in range(4):x+=omega/diagonal*(value-a@x)
        x+=level.P@self.cpu_mirror(level.R@(value-a@x),index+1)
        for _ in range(4):x+=omega/diagonal*(value-a@x)
        return x
    def close(self):
        if self.cuda is None:return
        previous=c.c_void_p();CUDA.check(self.driver.cuCtxGetCurrent(c.byref(previous)))
        try:CUDA.check(self.driver.cuCtxSetCurrent(self.cuda.context));self.cuda.close();self.cuda=None
        finally:CUDA.check(self.driver.cuCtxSetCurrent(previous))


def attach(reference,require_receipt=True):
    from .p2_spatial_campaign import NEW
    if require_receipt:
        record=json.loads((NEW/'GPU_preconditioner_qualification.json').read_text(encoding='utf-8'))
        if not record.get('passed') or record.get('implementation_sha256')!=digest():raise RuntimeError('GPU preconditioner qualification is stale')
    if not hasattr(reference.preconditioner,'levels'):raise RuntimeError('GPU preconditioner requires an AMG hierarchy')
    accelerated=GPUPreconditioner(reference.preconditioner)
    reference.pre=LinearOperator(reference.shape,matvec=accelerated,dtype=float)
    reference.solver_backend+='_GPU_AMG_experimental'
    return accelerated


def run():
    from .p2_dynamic import QuadraticDynamic
    from .p2_solver_backend import QualifiedQuadraticDynamic
    from .balanced_tube_mesh import mesh
    from .p2_spatial_campaign import NEW
    result={'state':'running','passed':False,'implementation_sha256':digest(),'physics_or_tolerance_changed':False,
        'Unity_backend_changed':False,'scope':'preconditioner_and_short_FEM_agreement_not_patient_dynamic_validation'}
    path=NEW/'GPU_preconditioner_qualification.json';path.write_text(json.dumps(result,indent=2),encoding='utf-8')
    cases=[]
    for hz in (240,480,960):
        args=mesh(4,2,12);baseline=QuadraticDynamic(*args,dt=1/hz);candidate=QualifiedQuadraticDynamic(*args,dt=1/hz)
        pre=attach(candidate,require_receipt=False)
        try:
            vector=np.random.default_rng(hz).normal(size=len(candidate.free))
            expected=pre.cpu_mirror(vector);actual=pre(vector)
            operator_error=float(np.linalg.norm(actual-expected)/np.linalg.norm(expected))
            if operator_error>1e-10:raise RuntimeError('CPU/GPU AMG mirror mismatch')
            error2=reference2=0.;minimum=1.;steps=[]
            for pressure in (200.,700.,300.,0.):
                baseline.advance(pressure);metrics=candidate.advance(pressure)
                delta=candidate.u-baseline.u;error2+=float(delta@delta);reference2+=float(baseline.u@baseline.u)
                minimum=min(minimum,metrics['minimum_quadrature_jacobian'])
                steps.append(metrics)
            error=float(np.sqrt(error2/reference2));passed=error<=1e-6 and minimum>0
            cases.append({'rate_hz':hz,'operator_mirror_error':operator_error,'full_FEM_trajectory_relative_L2':error,'passed':passed,'steps':steps})
            if not passed:raise RuntimeError('GPU preconditioned full FEM differs from CPU reference')
        finally:pre.close();candidate.close()
    result.update(state='complete',passed=True,cases=cases)
    path.write_text(json.dumps(result,indent=2),encoding='utf-8');print(json.dumps(result),flush=True)


if __name__=='__main__':
    try:run()
    except Exception as exc:
        from .p2_spatial_campaign import NEW
        path=NEW/'GPU_preconditioner_qualification.json';result=json.loads(path.read_text(encoding='utf-8'))
        result.update(state='failed',passed=False,error=str(exc));path.write_text(json.dumps(result,indent=2),encoding='utf-8');raise
