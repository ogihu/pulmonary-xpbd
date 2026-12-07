"""GPU-resident FP64 PCG for the SAME SPD linear FEM operator only."""
import ctypes as c
import numpy as np
from .gpu_cuda_runtime import CUDA

SOURCE=r'''
extern "C" __global__ void spmv(int n,const int* row,const int* col,const double* val,const double* x,double* y){int i=blockIdx.x*blockDim.x+threadIdx.x;if(i<n){double v=0;for(int j=row[i];j<row[i+1];j++)v+=val[j]*x[col[j]];y[i]=v;}}
extern "C" __global__ void init(int n,const double* b,const double* diag,double* x,double* r,double* z,double* p){int i=blockIdx.x*blockDim.x+threadIdx.x;if(i<n){x[i]=0;r[i]=b[i];z[i]=b[i]*diag[i];p[i]=z[i];}}
extern "C" __global__ void dot(int n,const double* a,const double* b,double* sum){__shared__ double s[128];int t=threadIdx.x,i=blockIdx.x*blockDim.x+t;s[t]=i<n?a[i]*b[i]:0;__syncthreads();for(int k=64;k;k/=2){if(t<k)s[t]+=s[t+k];__syncthreads();}if(t==0)atomicAdd(sum,s[0]);}
extern "C" __global__ void update(int n,double alpha,const double* p,const double* ap,const double* diag,double* x,double* r,double* z,double* sums){__shared__ double s[128],v[128];int t=threadIdx.x,i=blockIdx.x*blockDim.x+t;if(i<n){x[i]+=alpha*p[i];r[i]-=alpha*ap[i];z[i]=diag[i]*r[i];s[t]=r[i]*r[i];v[t]=r[i]*z[i];}else{s[t]=0;v[t]=0;}__syncthreads();for(int k=64;k;k/=2){if(t<k){s[t]+=s[t+k];v[t]+=v[t+k];}__syncthreads();}if(t==0){atomicAdd(sums,s[0]);atomicAdd(sums+1,v[0]);}}
extern "C" __global__ void direction(int n,double beta,const double* z,double* p){int i=blockIdx.x*blockDim.x+threadIdx.x;if(i<n)p[i]=z[i]+beta*p[i];}
'''


class ResidentCG:
    def __init__(self,matrix):
        self.matrix=matrix.tocsr();self.n=matrix.shape[0];self.cuda=CUDA(SOURCE);d=self.cuda
        self.row=d.upload(self.matrix.indptr.astype(np.int32));self.col=d.upload(self.matrix.indices.astype(np.int32));self.val=d.upload(self.matrix.data.astype(float));self.diag=d.upload(1/self.matrix.diagonal())
        self.b,self.x,self.r,self.z,self.p,self.ap=[d.upload(np.zeros(self.n)) for _ in range(6)];self.sums=d.upload(np.zeros(2))
    def dot(self,a,b):
        d=self.cuda;d.check(d.memset(self.sums,0,16));d.call('dot',self.n,c.c_int(self.n),a,b,self.sums);return float(d.download(self.sums,1)[0])
    def solve(self,b,rtol=1e-8,maxiter=5000):
        d=self.cuda;n=c.c_int(self.n);d.copy(self.b,np.asarray(b,dtype=float));d.call('init',self.n,n,self.b,self.diag,self.x,self.r,self.z,self.p)
        rz=self.dot(self.r,self.z);target=rtol**2*float(np.dot(b,b))
        if float(np.dot(b,b))==0:return np.zeros(self.n),0
        for iteration in range(1,maxiter+1):
            d.call('spmv',self.n,n,self.row,self.col,self.val,self.p,self.ap);pap=self.dot(self.p,self.ap)
            if pap<=0 or not np.isfinite(pap):raise RuntimeError('PCG requires a positive definite operator')
            alpha=rz/pap;d.check(d.memset(self.sums,0,16));d.call('update',self.n,n,c.c_double(alpha),self.p,self.ap,self.diag,self.x,self.r,self.z,self.sums)
            residual2,next_rz=d.download(self.sums,2)
            if residual2<=target:return d.download(self.x,self.n),iteration
            d.call('direction',self.n,n,c.c_double(next_rz/rz),self.z,self.p);rz=next_rz
        raise RuntimeError('GPU PCG failed its fixed residual target')
    def close(self):self.cuda.close()
