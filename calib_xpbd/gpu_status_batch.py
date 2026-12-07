"""GPU port of calib_xpbd.xpbd_stvk.XPBD (CUDA driver + NVRTC via src.gpu_cuda_runtime, read-only).

Adopted from the candidate in maintenance/xpbd_budget_ready_20261104 (driver backend); the
CuPy variant there is not used. One element per thread, colors launched in the CPU order,
symmetric color reversal as on the CPU. Pressure forces are gathered per node over its
faces in ascending face order (the CPU scatter order), so no floating-point atomics are
used. Compiled with --fmad=false. Agreement with the CPU is a measured tolerance per run,
not a guarantee; FP32 is a separate qualification from FP64.

Kernel status codes match xpbd_stvk.KERNEL_STATUS (1 nonfinite, 2 linear_block_failure,
3 displacement_bound); device checks and failure latch run every sweep.
Host status read is deferred to the end of each substep; failed states are frozen.
"""
from __future__ import annotations

import ctypes as ct
import time

import numpy as np

from calib_xpbd.xpbd_stvk import KERNEL_STATUS, UPDATES, XPBD

CUDA_SOURCE = r'''
typedef REAL R;
__device__ void constraints(int e,const R* u,const int* t,const R* g,const R* sv,
 const R* lt,int nonlinear,R* C,R* J){
 const int va[6]={0,1,2,0,1,0}, vb[6]={0,1,2,1,2,2};
 R F[9],s[6],de[72];
 for(int a=0;a<3;a++)for(int b=0;b<3;b++){
  R h=0;for(int n=0;n<4;n++)h+=u[3*t[4*e+n]+a]*g[12*e+3*n+b];
  F[3*a+b]=h+(a==b?1:0);
 }
 for(int r=0;r<6;r++){
  int a=va[r],b=vb[r];R v=0;
  if(nonlinear){for(int k=0;k<3;k++)v+=F[3*k+a]*F[3*k+b];s[r]=a==b?(v-1)/2:v;}
  else s[r]=a==b?F[3*a+a]-1:F[3*a+b]+F[3*b+a];
  for(int n=0;n<4;n++)for(int i=0;i<3;i++){
   R fa=nonlinear?F[3*i+a]:(i==a?1:0),fb=nonlinear?F[3*i+b]:(i==b?1:0);
   de[12*r+3*n+i]=a==b?g[12*e+3*n+a]*fa:g[12*e+3*n+a]*fb+fa*g[12*e+3*n+b];
  }
 }
 for(int c=0;c<6;c++){
  R v=0;for(int r=c;r<6;r++)v+=lt[6*c+r]*s[r];C[c]=sv[e]*v;
  for(int j=0;j<12;j++){v=0;for(int r=c;r<6;r++)v+=lt[6*c+r]*de[12*r+j];J[12*c+j]=sv[e]*v;}
 }
}
extern "C" __global__ void pressure(const R* points,const int* faces,const int* ptr,
 const int* adjacent,int n,R p,R* out,const int* gate){
 if(*gate)return;
 int i=blockDim.x*blockIdx.x+threadIdx.x;if(i>=n)return;
 R f[3]={0,0,0};
 for(int q=ptr[i];q<ptr[i+1];q++){
  int e=adjacent[q],a=faces[3*e],b=faces[3*e+1],c=faces[3*e+2];R x[3],y[3];
  for(int k=0;k<3;k++){x[k]=points[3*b+k]-points[3*a+k];y[k]=points[3*c+k]-points[3*a+k];}
  f[0]+=-p/6*(x[1]*y[2]-x[2]*y[1]);f[1]+=-p/6*(x[2]*y[0]-x[0]*y[2]);f[2]+=-p/6*(x[0]*y[1]-x[1]*y[0]);
 }for(int k=0;k<3;k++)out[3*i+k]=f[k];
}
extern "C" __global__ void project(R* u,const int* t,const R* g,const R* sv,const R* lt,
 const R* w,const int* order,int start,int size,R alpha,int nonlinear,int block,int update,
 R zeta,R* lam,R* stored,int* status,const int* gate){
 if(*gate)return;
 int q=blockDim.x*blockIdx.x+threadIdx.x;if(q>=size)return;int e=order[start+q];
 R C[6],J[72],A[36],rhs[6],sol[6],L[36],y[6];
 if(block){
  constraints(e,u,t,g,sv,lt,nonlinear,C,J);
  for(int c=0;c<6;c++){
   for(int d=0;d<=c;d++){R v=0;for(int j=0;j<12;j++)v+=J[12*c+j]*w[t[4*e+j/3]]*J[12*d+j];A[6*c+d]=A[6*d+c]=v;}
   A[6*c+c]+=alpha;rhs[c]=-C[c]-alpha*lam[6*e+c];
   if(update==1){rhs[c]=-C[c];for(int j=0;j<12;j++)rhs[c]+=J[12*c+j]*stored[12*e+j];}
  }
  for(int i=0;i<36;i++)L[i]=0;
  for(int i=0;i<6;i++)for(int j=0;j<=i;j++){
   R s=A[6*i+j];for(int k=0;k<j;k++)s-=L[6*i+k]*L[6*j+k];
   if(i==j){if(!(s>0)||!isfinite(s)){atomicMax(status,2);return;}L[6*i+j]=sqrt(s);}
   else L[6*i+j]=s/L[6*j+j];
  }
  for(int i=0;i<6;i++){R s=rhs[i];for(int k=0;k<i;k++)s-=L[6*i+k]*y[k];y[i]=s/L[6*i+i];}
  for(int i=5;i>=0;i--){R s=y[i];for(int k=i+1;k<6;k++)s-=L[6*k+i]*sol[k];sol[i]=s/L[6*i+i];}
  for(int j=0;j<12;j++){
   R v=0;for(int c=0;c<6;c++)v+=J[12*c+j]*sol[c];int node=t[4*e+j/3];R dx=w[node]*v;
   if(update==1){u[3*node+j%3]+=dx-stored[12*e+j];stored[12*e+j]=dx;}else u[3*node+j%3]+=dx;
  }
  for(int c=0;c<6;c++)lam[6*e+c]=update==1?sol[c]:lam[6*e+c]+sol[c];
 }else for(int c=0;c<6;c++){
  constraints(e,u,t,g,sv,lt,nonlinear,C,J);R den=alpha;
  for(int j=0;j<12;j++)den+=w[t[4*e+j/3]]*J[12*c+j]*J[12*c+j];
  R delta=(-C[c]-alpha*lam[6*e+c])/den,total=lam[6*e+c]+delta;
  if(update==1){R v=-C[c];for(int j=0;j<12;j++)v+=J[12*c+j]*stored[72*e+12*c+j];total=v/den;}
  for(int j=0;j<12;j++){
   int node=t[4*e+j/3],idx=72*e+12*c+j;R g0=w[node]*J[12*c+j],dx=g0*delta;
   if(update==1)dx=g0*total-stored[idx];
   if(update==2)dx=zeta*g0*delta+(1-zeta)*(g0*total-stored[idx]);
   u[3*node+j%3]+=dx;
   if(update==1)stored[idx]=g0*total;else if(update==2)stored[idx]+=dx;
  }lam[6*e+c]=total;
 }
}
extern "C" __global__ void begin_state(const R* rest,R* u,const R* v,const R* w,
 R dt,R retention,int follower,int n,R* old,R* pred,R* points){
 int i=blockDim.x*blockIdx.x+threadIdx.x;if(i>=n)return;
 for(int a=0;a<3;a++){int j=3*i+a;old[j]=u[j];pred[j]=w[i]>0?u[j]+retention*dt*v[j]:0;
  points[j]=rest[j]+(follower?pred[j]:0);}
}
extern "C" __global__ void initial_load(R* u,const R* pred,const R* w,const R* force,R* applied,R dt2,int n){
 int i=blockDim.x*blockIdx.x+threadIdx.x;if(i>=n)return;
 for(int a=0;a<3;a++){int j=3*i+a;u[j]=pred[j]+dt2*w[i]*force[j];applied[j]=force[j];}
}
extern "C" __global__ void points_state(const R* rest,const R* u,int n,R* points,const int* gate){
 if(*gate)return;
 int j=blockDim.x*blockIdx.x+threadIdx.x;if(j>=3*n)return;points[j]=rest[j]+u[j];
}
extern "C" __global__ void refresh_load(R* u,const R* w,const R* force,R* applied,R dt2,int n,const int* gate){
 if(*gate)return;
 int i=blockDim.x*blockIdx.x+threadIdx.x;if(i>=n)return;
 for(int a=0;a<3;a++){int j=3*i+a;if(w[i]>0)u[j]+=dt2*w[i]*(force[j]-applied[j]);applied[j]=force[j];}
}
extern "C" __global__ void finish_state(R* u,R* v,const R* old,const R* w,R dt,int n){
 int i=blockDim.x*blockIdx.x+threadIdx.x;if(i>=n)return;
 for(int a=0;a<3;a++){int j=3*i+a;if(w[i]==0)u[j]=0;v[j]=(u[j]-old[j])/dt;}
}
extern "C" __global__ void check_state(const R* u,int n,R bound,int* status,const int* gate){
 if(*gate)return;
 int j=blockDim.x*blockIdx.x+threadIdx.x;if(j>=3*n)return;
 if(!isfinite(u[j]))atomicMax(status,1);else if(fabs(u[j])>bound)atomicMax(status,3);
}
extern "C" __global__ void latch_failure(const int* status,int* gate,int sweep){
 if(blockIdx.x==0 && threadIdx.x==0 && *status && !*gate)*gate=sweep;
}
'''


class GPUXPBD:
    """Mirror of a configured CPU `XPBD` (same mesh, coloring, variant, compliance, bound)."""

    def __init__(self, cpu: XPBD, dtype: str = 'float64'):
        from src.gpu_cuda_runtime import CUDA
        if dtype not in ('float32', 'float64'):
            raise ValueError('dtype float32|float64')
        self.cpu, self.dtype = cpu, np.dtype(dtype)
        self.real = ct.c_double if dtype == 'float64' else ct.c_float
        self.n, self.ne = len(cpu.mesh.rest), len(cpu.mesh.tets)
        self.d = CUDA(CUDA_SOURCE.replace('REAL', 'double' if dtype == 'float64' else 'float'))
        self.allocated_bytes = 0
        try:
            self.rest = self._upload(cpu.mesh.rest)
            self.tets = self._upload(cpu.mesh.tets, np.int32)
            self.faces = self._upload(cpu.mesh.faces, np.int32)
            self.grad, self.sv, self.lt, self.w = (self._upload(x) for x in (cpu.grad, cpu.sqrtv, cpu.lt, cpu.w))
            self.order = self._upload(cpu.order, np.int32)
            self.pointer = cpu.pointer.copy()
            adjacent = [[] for _ in range(self.n)]
            for e, face in enumerate(cpu.mesh.faces):
                for node in face:
                    adjacent[int(node)].append(e)
            self.face_ptr = self._upload(np.r_[0, np.cumsum([len(a) for a in adjacent])], np.int32)
            self.adjacent = self._upload(np.array([e for a in adjacent for e in a]), np.int32)
            for name in ('u', 'v', 'old', 'pred', 'points', 'force', 'applied'):
                setattr(self, name, self._upload(np.zeros((self.n, 3))))
            self.lam = self._upload(np.zeros((self.ne, 6)))
            self.stored_count = self.ne * (12 if cpu.projector == 'block' else 72)
            self.stored = self._upload(np.zeros(self.stored_count))
            self.status = self._upload(np.zeros(1), np.int32)
            self.gate = self._upload(np.zeros(1), np.int32)
            self._events()
            original_call = self.d.call
            def guarded_call(name, n, *args):
                if name in ('pressure', 'project', 'points_state', 'refresh_load', 'check_state'):
                    args = (*args, self.gate)
                return original_call(name, n, *args)
            self.d.call = guarded_call
        except Exception:
            self.d.close()
            raise

    def _events(self):
        dll = self.d.dll
        for name, args in (('cuEventCreate', [ct.POINTER(ct.c_void_p), ct.c_uint]),
                           ('cuEventRecord', [ct.c_void_p, ct.c_void_p]),
                           ('cuEventSynchronize', [ct.c_void_p]),
                           ('cuEventElapsedTime', [ct.POINTER(ct.c_float), ct.c_void_p, ct.c_void_p]),
                           ('cuEventDestroy_v2', [ct.c_void_p])):
            fn = getattr(dll, name)
            fn.argtypes, fn.restype = args, ct.c_int
        self.event_start, self.event_end = ct.c_void_p(), ct.c_void_p()
        self.d.check(dll.cuEventCreate(ct.byref(self.event_start), 0))
        self.d.check(dll.cuEventCreate(ct.byref(self.event_end), 0))

    def _event_seconds(self) -> float:
        dll, ms = self.d.dll, ct.c_float()
        self.d.check(dll.cuEventSynchronize(self.event_end))
        self.d.check(dll.cuEventElapsedTime(ct.byref(ms), self.event_start, self.event_end))
        return ms.value * 1e-3

    def _upload(self, array, dtype=None):
        array = np.ascontiguousarray(array, dtype=self.dtype if dtype is None else dtype)
        self.allocated_bytes += array.nbytes
        return self.d.upload(array)

    def _read(self, ptr, shape, dtype=None):
        array = np.empty(shape, dtype=self.dtype if dtype is None else dtype)
        self.d.check(self.d.d2h(array.ctypes.data_as(ct.c_void_p), ptr, array.nbytes))
        return array

    def device_memory(self) -> dict:
        free, total = ct.c_size_t(), ct.c_size_t()
        fn = self.d.dll.cuMemGetInfo_v2
        fn.argtypes = [ct.POINTER(ct.c_size_t), ct.POINTER(ct.c_size_t)]
        fn.restype = ct.c_int
        self.d.check(fn(ct.byref(free), ct.byref(total)))
        return {'solver_buffers_bytes': int(self.allocated_bytes), 'device_used_bytes': int(total.value - free.value),
                'device_total_bytes': int(total.value)}

    def pressure(self, u, pressure_pa):
        """Pressure force at state u through the device kernel (for parity checks)."""
        self.d.check(self.d.memset(self.gate, 0, 4))
        self.d.copy(self.u, np.asarray(u, dtype=self.dtype))
        self.d.call('points_state', 3 * self.n, self.rest, self.u, ct.c_int(self.n), self.points)
        self._load(pressure_pa)
        self.d.check(self.d.sync())
        return self._read(self.force, (self.n, 3)).astype(np.float64)

    def _load(self, pressure_pa):
        self.d.call('pressure', self.n, self.points, self.faces, self.face_ptr, self.adjacent,
                    ct.c_int(self.n), self.real(pressure_pa), self.force)

    def step(self, u, v, pressure_pa, dt, iterations, substeps=1):
        """Same contract as XPBD.step: returns (u, v, info) on the host after the frame.

        `pressure_pa` may also be a sequence of one pressure per substep (load history inside
        the frame without host round trips)."""
        cpu, d, n = self.cpu, self.d, ct.c_int(self.n)
        if dt <= 0 or iterations < 1 or substeps < 1:
            raise ValueError('positive dt, iterations, substeps required')
        pressures = np.broadcast_to(np.asarray(pressure_pa, dtype=float), (substeps,))
        start = time.perf_counter()
        sub = dt / substeps
        d.copy(self.u, np.asarray(u, dtype=self.dtype))
        d.copy(self.v, np.asarray(v, dtype=self.dtype))
        alpha = self.real(cpu.compliance_scale / sub**2)
        dt2 = self.real(sub * sub)
        per_iteration = cpu.follower and cpu.pressure_update == 'iteration'
        update = ct.c_int(UPDATES[cpu.update])
        zeta = self.real(cpu.zeta if cpu.zeta is not None else 1.)
        sweeps, done, status, failed_at = 0, 0, 0, 0
        d.check(d.dll.cuEventRecord(self.event_start, None))
        for s in range(substeps):
            p = float(pressures[s])
            d.check(d.memset(self.gate, 0, 4))
            d.call('begin_state', self.n, self.rest, self.u, self.v, self.w, self.real(sub),
                   self.real(cpu.contract.retention(sub)), ct.c_int(int(cpu.follower)), n, self.old, self.pred, self.points)
            self._load(p)
            d.call('initial_load', self.n, self.u, self.pred, self.w, self.force, self.applied, dt2, n)
            d.check(d.memset(self.lam, 0, self.ne * 6 * self.dtype.itemsize))
            d.check(d.memset(self.stored, 0, self.stored_count * self.dtype.itemsize))
            d.check(d.memset(self.status, 0, 4))
            phase = cpu.sweep_phase(s)
            for it in range(iterations):
                if per_iteration:
                    d.call('points_state', 3 * self.n, self.rest, self.u, n, self.points)
                    self._load(p)
                    d.call('refresh_load', self.n, self.u, self.w, self.force, self.applied, dt2, n)
                colors = range(len(self.pointer) - 1)
                if cpu.symmetric and (it + phase) % 2:
                    colors = reversed(colors)
                for color in colors:
                    first, size = int(self.pointer[color]), int(self.pointer[color + 1] - self.pointer[color])
                    if size:
                        d.call('project', size, self.u, self.tets, self.grad, self.sv, self.lt, self.w, self.order,
                               ct.c_int(first), ct.c_int(size), alpha, ct.c_int(int(cpu.nonlinear)),
                               ct.c_int(int(cpu.projector == 'block')), update, zeta, self.lam, self.stored, self.status)
                d.call('check_state', 3 * self.n, self.u, n, self.real(cpu.displacement_bound_m), self.status)
                d.call('latch_failure', 1, self.status, self.gate, ct.c_int(it + 1))
            status = int(self._read(self.status, 1, np.int32)[0])
            if status:
                failed_at = sweeps + int(self._read(self.gate, 1, np.int32)[0])
            if status:
                sweeps = failed_at
                break
            sweeps += iterations
            d.call('finish_state', self.n, self.u, self.v, self.old, self.w, self.real(sub), n)
            done += 1
        d.check(d.dll.cuEventRecord(self.event_end, None))
        event_seconds = self._event_seconds()
        d.check(d.sync())
        u_out = self._read(self.u, (self.n, 3)).astype(np.float64)
        v_out = self._read(self.v, (self.n, 3)).astype(np.float64)
        info = cpu.counts(sweeps, done)
        info['pressure_evaluations'] += done + (1 if status else 0) if cpu.follower else 0
        info.update(color_order=cpu.color_order, status=KERNEL_STATUS[status], failed_at_sweep=int(failed_at),
                    wall_seconds=time.perf_counter() - start, gpu_event_seconds=event_seconds, device='gpu',
                    dtype=str(self.dtype))
        return u_out, v_out, info

    def close(self):
        for event in (getattr(self, 'event_start', None), getattr(self, 'event_end', None)):
            if event is not None and event.value:
                self.d.dll.cuEventDestroy_v2(event)
        self.d.close()
