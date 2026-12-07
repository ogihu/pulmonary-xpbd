"""GPU FP64 StVK tangent; state resident per Newton solve, host GMRES/LU."""
import ctypes as c
import numpy as np
from .gpu_cuda_runtime import CUDA
from .gpu_resident_cg import SOURCE as CG_SOURCE
from .gpu_amg import SOURCE as AMG_SOURCE,GPUAMG

SOURCE=r'''
extern "C" __global__ void scatter(int n,const int* free,const double* x,double* full){int i=blockIdx.x*blockDim.x+threadIdx.x;if(i<n)full[free[i]]=x[i];}
extern "C" __global__ void gather(int n,const int* free,const double* mass,const double* x,const double* full,double* y){int i=blockIdx.x*blockDim.x+threadIdx.x;if(i<n)y[i]=mass[i]*x[i]+full[free[i]];}
extern "C" __global__ void elements(int ne,const int* tet,const double* inv,const double* vol,const double* ff,const double* ss,const double* dir,double mu,double lam,double* out){
 int e=blockIdx.x*blockDim.x+threadIdx.x;if(e>=ne)return;double df[9],de[9],ds[9],dp[9];const double* F=ff+9*e;const double* S=ss+9*e;const double* D=inv+9*e;const int* t=tet+4*e;
 for(int a=0;a<3;a++)for(int b=0;b<3;b++){double v=0;for(int k=0;k<3;k++)v+=(dir[3*t[k+1]+a]-dir[3*t[0]+a])*D[3*k+b];df[3*a+b]=v;}
 double tr=0;for(int a=0;a<3;a++){for(int b=0;b<3;b++){double v=0;for(int k=0;k<3;k++)v+=df[3*k+a]*F[3*k+b]+F[3*k+a]*df[3*k+b];de[3*a+b]=.5*v;}tr+=de[3*a+a];}
 for(int a=0;a<3;a++)for(int b=0;b<3;b++)ds[3*a+b]=2*mu*de[3*a+b]+(a==b?lam*tr:0);
 for(int a=0;a<3;a++)for(int b=0;b<3;b++){double v=0;for(int k=0;k<3;k++)v+=df[3*a+k]*S[3*k+b]+F[3*a+k]*ds[3*k+b];dp[3*a+b]=v;}
 for(int k=0;k<3;k++)for(int a=0;a<3;a++){double v=0;for(int b=0;b<3;b++)v+=vol[e]*dp[3*a+b]*D[3*k+b];atomicAdd(out+3*t[k+1]+a,v);atomicAdd(out+3*t[0]+a,-v);}
}
extern "C" __global__ void pressure(int nf,const int* faces,const double* points,const double* dir,double p,double* out){int e=blockIdx.x*blockDim.x+threadIdx.x;if(e>=nf)return;const int* t=faces+3*e;
 for(int axis=0;axis<3;axis++){int j=(axis+1)%3,k=(axis+2)%3;double ej=points[3*t[1]+j]-points[3*t[0]+j],ek=points[3*t[1]+k]-points[3*t[0]+k],fj=points[3*t[2]+j]-points[3*t[0]+j],fk=points[3*t[2]+k]-points[3*t[0]+k];double dj=dir[3*t[1]+j]-dir[3*t[0]+j],dk=dir[3*t[1]+k]-dir[3*t[0]+k],gj=dir[3*t[2]+j]-dir[3*t[0]+j],gk=dir[3*t[2]+k]-dir[3*t[0]+k];double v=p/6*(dj*fk-dk*fj+ej*gk-ek*gj);for(int a=0;a<3;a++)atomicAdd(out+3*t[a]+axis,v);}}
'''


class GPUFEMTangent:
    def __init__(self,backend,free,massdt):
        self.cpu=backend;self.free=np.asarray(free);self.massdt=np.asarray(massdt);self.cuda=CUDA(SOURCE+CG_SOURCE+AMG_SOURCE);d=self.cuda;self.multigrid=None
        self.tets=d.upload(backend.tets.astype(np.int32));self.inv=d.upload(backend.inv);self.vol=d.upload(backend.vol);self.faces=d.upload(backend.faces.astype(np.int32));self.mapping=d.upload(self.free.astype(np.int32));self.mass=d.upload(massdt)
        self.f=d.upload(np.zeros_like(backend.f));self.s=d.upload(np.zeros_like(backend.s));self.points=d.upload(backend.rest)
        self.x=d.upload(np.zeros(len(free)));self.direction=d.upload(np.zeros_like(backend.rest));self.output=d.upload(np.zeros_like(backend.rest));self.y=d.upload(np.zeros(len(free)))
        self.r,self.z,self.p,self.ap,self.b=[d.upload(np.zeros(len(free))) for _ in range(5)];self.sums=d.upload(np.zeros(2));self.diagonal=d.upload(1/massdt)
    def update_state(self):
        self.cuda.copy(self.f,self.cpu.f);self.cuda.copy(self.s,self.cpu.s);self.cuda.copy(self.points,self.cpu.rest+self.cpu.u)
    def matvec(self,x):
        d=self.cuda;n=len(self.free);d.copy(self.x,np.asarray(x,dtype=np.float64));self.resident_matvec(self.x,self.y)
        return d.download(self.y,n)
    def resident_matvec(self,x,y):
        d=self.cuda;n=len(self.free);d.check(d.memset(self.output,0,self.cpu.rest.nbytes))
        d.call('scatter',n,c.c_int(n),self.mapping,x,self.direction)
        d.call('elements',len(self.cpu.tets),c.c_int(len(self.cpu.tets)),self.tets,self.inv,self.vol,self.f,self.s,self.direction,c.c_double(self.cpu.mu),c.c_double(self.cpu.lam),self.output)
        if len(self.cpu.faces):d.call('pressure',len(self.cpu.faces),c.c_int(len(self.cpu.faces)),self.faces,self.points,self.direction,c.c_double(self.cpu.pressure),self.output)
        d.call('gather',n,c.c_int(n),self.mapping,self.mass,x,self.output,y)
    def set_diagonal(self,diagonal):
        if np.any(diagonal<=0):raise ValueError('PCG preconditioner must be positive')
        self.cuda.copy(self.diagonal,1/np.asarray(diagonal))
    def set_multigrid(self,hierarchy):self.multigrid=GPUAMG(self.cuda,hierarchy)
    def dot(self,a,b):
        d=self.cuda;d.check(d.memset(self.sums,0,16));d.call('dot',len(self.free),c.c_int(len(self.free)),a,b,self.sums);return float(d.download(self.sums,1)[0])
    def solve(self,b,rtol=1e-3,maxiter=8000):
        d=self.cuda;size=len(self.free);n=c.c_int(size);b=np.asarray(b,dtype=float);norm2=float(np.dot(b,b))
        if norm2==0:return np.zeros(size),0
        d.copy(self.b,b);d.call('init',size,n,self.b,self.diagonal,self.x,self.r,self.z,self.p)
        if self.multigrid is not None:self.multigrid.apply(self.r,self.z);d.call('direction',size,n,c.c_double(0.),self.z,self.p)
        rz=self.dot(self.r,self.z)
        for iteration in range(1,maxiter+1):
            self.resident_matvec(self.p,self.ap);pap=self.dot(self.p,self.ap)
            if pap<=0 or not np.isfinite(pap):raise RuntimeError('Nonpositive curvature: resident PCG is not valid for this state')
            d.check(d.memset(self.sums,0,16));d.call('update',size,n,c.c_double(rz/pap),self.p,self.ap,self.diagonal,self.x,self.r,self.z,self.sums)
            residual2,next_rz=d.download(self.sums,2)
            if residual2<=rtol**2*norm2:return d.download(self.x,size),iteration
            if self.multigrid is not None:self.multigrid.apply(self.r,self.z);next_rz=self.dot(self.r,self.z)
            d.call('direction',size,n,c.c_double(next_rz/rz),self.z,self.p);rz=next_rz
        raise RuntimeError('Resident nonlinear PCG iteration limit')
    def close(self):self.cuda.close()
