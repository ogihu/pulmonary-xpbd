"""FP64 GPU replay of the PyAMG Chebyshev V-cycle used by the P1 auxiliary space.

Fine levels run on the GPU with the hierarchy, Chebyshev coefficients and
summation order of PyAMG/SciPy BSR products. The smallest levels and the
coarse solve are delegated back to the original CPU hierarchy.
"""
import ctypes as c
import numpy as np

SOURCE=r'''
extern "C" __global__ void bsr_apply(int n,int R,int C,const int* indptr,const int* indices,const double* data,const double* x,double a,const double* v,double s,double* out){
 int row=blockIdx.x*blockDim.x+threadIdx.x;if(row>=n)return;
 int block=row/R,local=row%R;double sum=0.;
 for(int k=indptr[block];k<indptr[block+1];k++){
   const double* entries=data+(long long)k*R*C+local*C;const double* values=x+(long long)indices[k]*C;
   for(int j=0;j<C;j++)sum+=entries[j]*values[j];
 }
 out[row]=a*v[row]+s*sum;
}
extern "C" __global__ void vector_scale(int n,double a,const double* v,double* out){
 int i=blockIdx.x*blockDim.x+threadIdx.x;if(i<n)out[i]=a*v[i];
}
extern "C" __global__ void vector_add(int n,const double* v,double* out){
 int i=blockIdx.x*blockDim.x+threadIdx.x;if(i<n)out[i]+=v[i];
}
extern "C" __global__ void aux_scatter(int n,const int* nodes,const double* value,double* fine){
 int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=n)return;
 for(int a=0;a<3;a++)fine[3*nodes[i]+a]=value[3*i+a];
}
extern "C" __global__ void aux_restrict(int ncorner,const int* ptr,const int* edge,const double* fine,double* rhs){
 int corner=blockIdx.x*blockDim.x+threadIdx.x;if(corner>=ncorner)return;
 for(int a=0;a<3;a++){
   double sum=fine[3*corner+a];
   for(int k=ptr[corner];k<ptr[corner+1];k++)sum+=.5*fine[3*(ncorner+edge[k])+a];
   rhs[3*corner+a]=sum;
 }
}
extern "C" __global__ void aux_gather(int m,const int* nodes,const double* source,double* out){
 int k=blockIdx.x*blockDim.x+threadIdx.x;if(k>=m)return;
 for(int a=0;a<3;a++)out[3*k+a]=source[3*nodes[k]+a];
}
extern "C" __global__ void aux_combine(int n,int ncorner,const int* nodes,const int* edges,const double* inverse,const double* fine,const double* coarse,double* out){
 int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=n)return;
 int p=nodes[i];
 for(int a=0;a<3;a++){
   double prolonged;
   if(p<ncorner)prolonged=coarse[3*p+a];
   else{int e=p-ncorner;prolonged=.5*(coarse[3*edges[2*e]+a]+coarse[3*edges[2*e+1]+a]);}
   const double* row=inverse+9*(long long)i+3*a;
   double sum=row[0]*fine[3*p]+row[1]*fine[3*p+1]+row[2]*fine[3*p+2];
   out[3*i+a]=sum+prolonged;
 }
}
'''


def chebyshev_coefficients(smoother):
    if getattr(smoother,'__name__','')!='chebyshev' or smoother.__closure__ is None:
        raise RuntimeError('GPU V-cycle requires the PyAMG Chebyshev smoother')
    state=dict(zip(smoother.__code__.co_freevars,(cell.cell_contents for cell in smoother.__closure__)))
    if state.get('iterations')!=1:raise RuntimeError('GPU V-cycle supports one Chebyshev iteration')
    return [float(value) for value in state['coefficients']]


class DeviceMatrix:
    def __init__(self,cuda,matrix):
        if matrix.format=='bsr':R,C=matrix.blocksize
        else:matrix=matrix.tocsr();R=C=1
        matrix.sort_indices()
        self.rows=int(matrix.shape[0]);self.R=int(R);self.C=int(C)
        self.indptr=cuda.upload(matrix.indptr.astype(np.int32))
        self.indices=cuda.upload(matrix.indices.astype(np.int32))
        self.data=cuda.upload(np.ascontiguousarray(matrix.data,dtype=np.float64).ravel())
        self.bytes=matrix.indptr.size*4+matrix.indices.size*4+matrix.data.size*8


class GPUVCycle:
    def __init__(self,cuda,hierarchy,minimum_rows=5000):
        self.cuda=d=cuda;self.hierarchy=hierarchy;self.levels=[];self.device_bytes=0
        levels=hierarchy.levels
        for index,level in enumerate(levels[:-1]):
            if level.A.shape[0]<minimum_rows:break
            n=int(level.A.shape[0]);nc=int(levels[index+1].A.shape[0])
            entry=dict(n=n,nc=nc,A=DeviceMatrix(d,level.A),R=DeviceMatrix(d,level.R),P=DeviceMatrix(d,level.P),
                pre=chebyshev_coefficients(level.presmoother),post=chebyshev_coefficients(level.postsmoother))
            for name in ('b','x','r','h','g'):entry[name]=self.allocate(n*8)
            entry['cb']=self.allocate(nc*8);entry['cx']=self.allocate(nc*8)
            self.device_bytes+=entry['A'].bytes+entry['R'].bytes+entry['P'].bytes+5*n*8+2*nc*8
            self.levels.append(entry)
        if not self.levels:raise RuntimeError('No AMG level is large enough for the GPU V-cycle')
        self.tail=len(self.levels)

    def release_host_levels(self):
        # The CPU hierarchy is still needed for the tail levels and coarse solve.
        for level in self.hierarchy.levels[:self.tail]:
            level.A=level.P=level.R=None

    def allocate(self,size):
        d=self.cuda;pointer=c.c_uint64();d.check(d.alloc(c.byref(pointer),max(size,8)));d.buffers.append(pointer)
        return pointer

    def apply(self,matrix,x,a,v,s,out):
        self.cuda.call('bsr_apply',matrix.rows,c.c_int(matrix.rows),c.c_int(matrix.R),c.c_int(matrix.C),
            matrix.indptr,matrix.indices,matrix.data,x,c.c_double(a),v,c.c_double(s),out)

    def polynomial(self,level,rhs,coefficients,accumulate):
        # x += p(A) rhs by Horner's rule, as pyamg.relaxation.polynomial.
        d=self.cuda;n=level['n'];h,g=level['h'],level['g']
        d.call('vector_scale',n,c.c_int(n),c.c_double(coefficients[0]),rhs,h)
        for coefficient in coefficients[1:]:
            self.apply(level['A'],h,coefficient,rhs,1.,g);h,g=g,h
        if accumulate:d.call('vector_add',n,c.c_int(n),h,level['x'])
        else:d.call('vector_scale',n,c.c_int(n),c.c_double(1.),h,level['x'])

    def cycle(self,index):
        level=self.levels[index]
        # Presmoothing starts from x=0, so pyamg uses residual=b.
        self.polynomial(level,level['b'],level['pre'],False)
        self.apply(level['A'],level['x'],1.,level['b'],-1.,level['r'])
        if index+1<self.tail:
            following=self.levels[index+1]
            self.apply(level['R'],level['r'],0.,level['r'],1.,following['b'])
            self.cycle(index+1);coarse=following['x']
        else:
            self.apply(level['R'],level['r'],0.,level['r'],1.,level['cb'])
            rhs=self.cuda.download(level['cb'],level['nc']);ml=self.hierarchy
            if self.tail==len(ml.levels)-1:answer=ml.coarse_solver(ml.levels[-1].A,rhs)
            else:
                answer=np.zeros_like(rhs);ml._MultilevelSolver__solve(self.tail,answer,rhs,'V')
            self.cuda.copy(level['cx'],np.asarray(answer,dtype=np.float64).ravel());coarse=level['cx']
        self.apply(level['P'],coarse,1.,level['x'],1.,level['x'])
        self.apply(level['A'],level['x'],1.,level['b'],-1.,level['r'])
        self.polynomial(level,level['r'],level['post'],True)

    def __call__(self,rhs):
        rhs=np.ascontiguousarray(rhs,dtype=np.float64).ravel();level=self.levels[0]
        if rhs.size!=level['n']:raise ValueError('Incorrect V-cycle right-hand side size')
        self.cuda.copy(level['b'],rhs);self.cycle(0)
        return self.cuda.download(level['x'],level['n'])


class GPUAuxiliarySpace:
    """Device version of p2_p_multigrid.AuxiliarySpace.apply with the same sums."""
    def __init__(self,cuda,space,vcycle):
        self.cuda=d=cuda;self.vcycle=vcycle;self.shape=space.shape
        self.n=len(space.nodes);self.nnode=int(space.nnode);self.ncorner=int(space.ncorner)
        self.m=len(space.coarse_nodes)
        if 3*self.m!=vcycle.levels[0]['n']:raise ValueError('Coarse nodes do not match the AMG hierarchy')
        edges=np.ascontiguousarray(space.edges,dtype=np.int32)
        # Per-corner edge lists in ascending edge order reproduce the CPU
        # restriction loop exactly.
        corners=edges.ravel();order=np.argsort(corners,kind='stable')
        ptr=np.zeros(self.ncorner+1,dtype=np.int32);np.cumsum(np.bincount(corners,minlength=self.ncorner),out=ptr[1:])
        self.nodes=d.upload(space.nodes.astype(np.int32));self.edges=d.upload(edges)
        self.ptr=d.upload(ptr);self.edge=d.upload((order//2).astype(np.int32))
        self.coarse_nodes=d.upload(space.coarse_nodes.astype(np.int32))
        self.inverse=d.upload(np.ascontiguousarray(space.inverse,dtype=np.float64))
        self.value=vcycle.allocate(self.n*24);self.fine=vcycle.allocate(self.nnode*24)
        self.rhs=vcycle.allocate(self.ncorner*24);self.coarse=vcycle.allocate(self.ncorner*24)
        self.out=vcycle.allocate(self.n*24)
        del corners,order,ptr

    def apply(self,value):
        d=self.cuda;value=np.ascontiguousarray(value,dtype=np.float64).ravel()
        if value.size!=3*self.n:raise ValueError('Incorrect preconditioner input size')
        level=self.vcycle.levels[0]
        d.copy(self.value,value);d.check(d.memset(self.fine,0,self.nnode*24))
        d.call('aux_scatter',self.n,c.c_int(self.n),self.nodes,self.value,self.fine)
        d.call('aux_restrict',self.ncorner,c.c_int(self.ncorner),self.ptr,self.edge,self.fine,self.rhs)
        d.call('aux_gather',self.m,c.c_int(self.m),self.coarse_nodes,self.rhs,level['b'])
        self.vcycle.cycle(0)
        d.check(d.memset(self.coarse,0,self.ncorner*24))
        d.call('aux_scatter',self.m,c.c_int(self.m),self.coarse_nodes,level['x'],self.coarse)
        d.call('aux_combine',self.n,c.c_int(self.n),c.c_int(self.ncorner),self.nodes,self.edges,
            self.inverse,self.fine,self.coarse,self.out)
        return d.download(self.out,3*self.n)
