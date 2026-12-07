"""Optional FP64 CUDA P2 tangent. CPU residual/constitutive equations stay intact."""
import ctypes as c
import numpy as np
from .gpu_cuda_runtime import CUDA

SOURCE=r'''
extern "C" __global__ void quadratic_volume(int ne,int nq,const int* cells,const double* gl,const double* derivative,const double* weights,const double* volume,const double* ff,const double* ss,const double* direction,double mu,double lam,double* out){
 int index=blockIdx.x*blockDim.x+threadIdx.x;if(index>=ne*nq)return;
 int e=index/nq,q=index%nq;const int* nodes=cells+10*e;const double* F=ff+9*index;const double* S=ss+9*index;
 double grad[30],df[9],de[9],ds[9],dp[9];
 for(int n=0;n<10;n++)for(int b=0;b<3;b++){double v=0;for(int k=0;k<4;k++)v+=derivative[(q*10+n)*4+k]*gl[(e*4+k)*3+b];grad[3*n+b]=v;}
 for(int a=0;a<3;a++)for(int b=0;b<3;b++){double v=0;for(int n=0;n<10;n++)v+=direction[3*nodes[n]+a]*grad[3*n+b];df[3*a+b]=v;}
 double tr=0;for(int a=0;a<3;a++){for(int b=0;b<3;b++){double v=0;for(int k=0;k<3;k++)v+=df[3*k+a]*F[3*k+b]+F[3*k+a]*df[3*k+b];de[3*a+b]=.5*v;}tr+=de[3*a+a];}
 for(int a=0;a<3;a++)for(int b=0;b<3;b++)ds[3*a+b]=2*mu*de[3*a+b]+(a==b?lam*tr:0);
 for(int a=0;a<3;a++)for(int b=0;b<3;b++){double v=0;for(int k=0;k<3;k++)v+=df[3*a+k]*S[3*k+b]+F[3*a+k]*ds[3*k+b];dp[3*a+b]=v;}
 for(int n=0;n<10;n++)for(int a=0;a<3;a++){double v=0;for(int b=0;b<3;b++)v+=dp[3*a+b]*grad[3*n+b];atomicAdd(out+3*nodes[n]+a,volume[e]*weights[q]*v);}
}
extern "C" __global__ void quadratic_pressure(int nf,int nq,const int* faces,const double* points,const double* direction,const double* derivative,const double* values,const double* weights,double pressure,double* out){
 int index=blockIdx.x*blockDim.x+threadIdx.x;if(index>=nf*nq)return;int e=index/nq,q=index%nq;const int* nodes=faces+6*e;double tr[3],ts[3],dr[3],ds[3];
 for(int a=0;a<3;a++){tr[a]=ts[a]=dr[a]=ds[a]=0;for(int n=0;n<6;n++){double r=derivative[(q*6+n)*2],s=derivative[(q*6+n)*2+1];tr[a]+=points[3*nodes[n]+a]*r;ts[a]+=points[3*nodes[n]+a]*s;dr[a]+=direction[3*nodes[n]+a]*r;ds[a]+=direction[3*nodes[n]+a]*s;}}
 for(int a=0;a<3;a++){int b=(a+1)%3,k=(a+2)%3;double normal=dr[b]*ts[k]-dr[k]*ts[b]+tr[b]*ds[k]-tr[k]*ds[b];for(int n=0;n<6;n++)atomicAdd(out+3*nodes[n]+a,pressure*weights[q]*values[q*6+n]*normal);}
}
'''


class GPUQuadraticTangent:
    def __init__(self,backend):
        self.cpu=backend;self.state=None;self.cuda=CUDA(SOURCE)
        try:self._allocate(backend)
        except Exception:
            self.close();raise
    def _allocate(self,backend):
        d=self.cuda
        self.cells=d.upload(backend.cells.astype(np.int32));self.gl=d.upload(backend.gl)
        self.derivatives=d.upload(backend.derivatives);self.weights=d.upload(backend.weights);self.volume=d.upload(backend.volume)
        self.f=d.upload(backend.fs);self.s=d.upload(backend.ss);self.points=d.upload(backend.rest)
        self.faces=d.upload(backend.faces.astype(np.int32));self.fd=d.upload(backend.face_derivatives)
        self.fn=d.upload(backend.face_n);self.fw=d.upload(backend.face_weights)
        self.direction=d.upload(np.zeros_like(backend.rest));self.output=d.upload(np.zeros_like(backend.rest))
    def __call__(self,direction):
        b=self.cpu;d=self.cuda
        if d is None:raise RuntimeError('P2 GPU tangent is closed')
        if not b.ready:raise RuntimeError('Evaluate before tangent')
        direction=np.asarray(direction,dtype=np.float64)
        if direction.shape!=b.rest.shape:raise ValueError('P2 tangent direction has the wrong shape')
        if self.state is None or not np.array_equal(self.state,b.u):
            d.copy(self.f,b.fs);d.copy(self.s,b.ss);d.copy(self.points,b.rest+b.u);self.state=b.u.copy()
        d.copy(self.direction,direction);d.check(d.memset(self.output,0,b.rest.nbytes))
        nq=len(b.weights)
        d.call('quadratic_volume',len(b.cells)*nq,c.c_int(len(b.cells)),c.c_int(nq),self.cells,self.gl,self.derivatives,
               self.weights,self.volume,self.f,self.s,self.direction,c.c_double(b.mu),c.c_double(b.lam),self.output)
        if len(b.faces):
            nq=len(b.face_weights)
            d.call('quadratic_pressure',len(b.faces)*nq,c.c_int(len(b.faces)),c.c_int(nq),self.faces,self.points,self.direction,
                   self.fd,self.fn,self.fw,c.c_double(b.pressure),self.output)
        return d.download(self.output,b.rest.size).reshape(b.rest.shape)
    def close(self):
        if self.cuda is not None:self.cuda.close();self.cuda=None
