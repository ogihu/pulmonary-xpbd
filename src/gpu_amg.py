"""Symmetric weighted-Jacobi AMG V-cycle on resident GPU arrays."""
import ctypes as c
import numpy as np

SOURCE=r'''
extern "C" __global__ void jacobi(int n,double omega,const double* inverse,const double* b,const double* ax,double* x){int i=blockIdx.x*blockDim.x+threadIdx.x;if(i<n)x[i]+=omega*inverse[i]*(b[i]-ax[i]);}
extern "C" __global__ void difference(int n,const double* b,const double* ax,double* r){int i=blockIdx.x*blockDim.x+threadIdx.x;if(i<n)r[i]=b[i]-ax[i];}
extern "C" __global__ void accumulate(int n,double* x,const double* y){int i=blockIdx.x*blockDim.x+threadIdx.x;if(i<n)x[i]+=y[i];}
extern "C" __global__ void dense(int n,const double* inverse,const double* b,double* x){int i=blockIdx.x*blockDim.x+threadIdx.x;if(i<n){double v=0;for(int j=0;j<n;j++)v+=inverse[i*n+j]*b[j];x[i]=v;}}
'''


class GPUAMG:
    def __init__(self,cuda,hierarchy,sweeps=4):
        self.cuda=cuda;self.levels=[];self.sweeps=sweeps
        def matrix(a):
            a=a.tocsr();return (a.shape[0],cuda.upload(a.indptr.astype(np.int32)),cuda.upload(a.indices.astype(np.int32)),cuda.upload(a.data.astype(float)))
        for index,level in enumerate(hierarchy.levels):
            a=level.A.tocsr();diagonal=a.diagonal()
            if np.any(diagonal<=0):raise ValueError('AMG requires positive level diagonals')
            bound=float(np.max(np.asarray(abs(a).sum(axis=1)).ravel()/diagonal));n=a.shape[0]
            item={'n':n,'A':matrix(a),'inverse':cuda.upload(1/diagonal),'omega':1.3/bound,
                  'b':cuda.upload(np.zeros(n)),'x':cuda.upload(np.zeros(n)),'r':cuda.upload(np.zeros(n)),'tmp':cuda.upload(np.zeros(n))}
            if index<len(hierarchy.levels)-1:item.update(P=matrix(level.P),R=matrix(level.R))
            else:
                dense=a.toarray()
                if np.linalg.eigvalsh((dense+dense.T)*.5).min()<=0:raise ValueError('Non-SPD coarse AMG matrix')
                item['dense_inverse']=cuda.upload(np.linalg.inv(dense))
            self.levels.append(item)
    def spmv(self,matrix,x,y):
        n,row,col,val=matrix;self.cuda.call('spmv',n,c.c_int(n),row,col,val,x,y)
    def cycle(self,index):
        d=self.cuda;l=self.levels[index];n=l['n'];d.check(d.memset(l['x'],0,n*8))
        if index==len(self.levels)-1:
            d.call('dense',n,c.c_int(n),l['dense_inverse'],l['b'],l['x']);return
        for _ in range(self.sweeps):
            self.spmv(l['A'],l['x'],l['tmp']);d.call('jacobi',n,c.c_int(n),c.c_double(l['omega']),l['inverse'],l['b'],l['tmp'],l['x'])
        self.spmv(l['A'],l['x'],l['tmp']);d.call('difference',n,c.c_int(n),l['b'],l['tmp'],l['r'])
        self.spmv(l['R'],l['r'],self.levels[index+1]['b']);self.cycle(index+1)
        self.spmv(l['P'],self.levels[index+1]['x'],l['tmp']);d.call('accumulate',n,c.c_int(n),l['x'],l['tmp'])
        for _ in range(self.sweeps):
            self.spmv(l['A'],l['x'],l['tmp']);d.call('jacobi',n,c.c_int(n),c.c_double(l['omega']),l['inverse'],l['b'],l['tmp'],l['x'])
    def apply(self,r,z):
        d=self.cuda;n=self.levels[0]['n'];d.check(d.d2d(self.levels[0]['b'],r,n*8));self.cycle(0);d.check(d.d2d(z,self.levels[0]['x'],n*8))
