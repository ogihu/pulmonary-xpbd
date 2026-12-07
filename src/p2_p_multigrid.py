"""Experimental P2/P1 auxiliary-space preconditioner with bounded material state.

No fine-grid sparse matrix is stored. Fine blocks are the exact rest-state P2
stiffness/consistent-mass diagonal. Coarse correction uses linear corner-node
interpolation. The physical residual remains the original nonlinear P2 FEM.
"""
import time
import numpy as np
from numba import njit
from scipy.sparse.linalg import LinearOperator,splu,lgmres
from .p2_chunked_state import ChunkedQuadraticStVK
from .p2_elements import PAIRS
from .low_memory_preconditioner import build
from .fem_discretization import rigid_modes


@njit(cache=True)
def endpoints(cells,corners,pairs,ncorner,nnode):
    result=np.full((nnode-ncorner,2),-1,dtype=np.int32)
    for e in range(len(cells)):
        for i in range(6):
            index=cells[e,i+4]-ncorner
            result[index,0]=corners[e,pairs[i,0]];result[index,1]=corners[e,pairs[i,1]]
    if np.any(result<0):raise ValueError('Missing midside node')
    return result


@njit(cache=True)
def fine_diagonal(cells,gl,volume,derivatives,weights,values,nnode,mu,lam,dt):
    blocks=np.zeros((nnode,3,3));grad=np.empty(3)
    for e in range(len(cells)):
        for q in range(len(weights)):
            scale=volume[e]*weights[q]
            for i in range(10):
                for a in range(3):
                    grad[a]=0.
                    for k in range(4):grad[a]+=derivatives[q,i,k]*gl[e,k,a]
                squared=0.
                for a in range(3):squared+=grad[a]*grad[a]
                mass=1000.*values[q,i]*values[q,i]/dt**2
                for a in range(3):
                    for b in range(3):
                        blocks[cells[e,i],a,b]+=scale*((lam+mu)*grad[a]*grad[b]+(mu*squared+mass if a==b else 0.))
    return blocks


@njit(cache=True)
def restrict(value,edges,ncorner):
    result=value[:ncorner].copy()
    for i in range(len(edges)):
        for a in range(3):
            v=.5*value[ncorner+i,a]
            result[edges[i,0],a]+=v;result[edges[i,1],a]+=v
    return result


@njit(cache=True)
def prolong(value,edges):
    result=np.empty((len(value)+len(edges),3));result[:len(value)]=value
    for i in range(len(edges)):
        for a in range(3):result[len(value)+i,a]=.5*(value[edges[i,0],a]+value[edges[i,1],a])
    return result


class AuxiliarySpace:
    def __init__(self,b,rest,tets,fixed,dt):
        self.nodes=np.flatnonzero(~b.fixed);self.nnode=len(b.rest);self.ncorner=len(rest)
        self.edges=endpoints(b.cells,b.corners,np.asarray(PAIRS),len(rest),len(b.rest))
        matrix,self.coarse_nodes,_=build(rest,tets,fixed,dt=dt)
        if len(self.coarse_nodes)<5000:
            self.coarse=splu(matrix.tocsc()).solve
        else:
            import pyamg
            # Chebyshev needs only matrix-vector products; on the patient Newton
            # system it matched symmetric Gauss-Seidel iteration counts.
            smoother=('chebyshev',{'degree':3,'iterations':1})
            self.hierarchy=pyamg.smoothed_aggregation_solver(matrix,B=rigid_modes(rest[self.coarse_nodes]),
                max_coarse=100,symmetry='symmetric',presmoother=smoother,postsmoother=smoother)
            self.coarse=self.hierarchy.aspreconditioner().matvec
        diagonal=fine_diagonal(b.cells,b.gl,b.volume,b.derivatives,b.weights,b.n,len(b.rest),b.mu,b.lam,dt)
        self.inverse=np.linalg.inv(diagonal[self.nodes]);self.shape=(3*len(self.nodes),)*2
    def apply(self,value):
        fine=np.zeros((self.nnode,3));fine[self.nodes]=np.asarray(value).reshape(-1,3)
        rhs=restrict(fine,self.edges,self.ncorner)
        coarse=np.zeros((self.ncorner,3))
        coarse[self.coarse_nodes]=self.coarse(rhs[self.coarse_nodes].ravel()).reshape(-1,3)
        result=np.einsum('nij,nj->ni',self.inverse,fine[self.nodes])
        result+=prolong(coarse,self.edges)[self.nodes]
        return result.ravel()


class RecycledKrylov:
    def __init__(self):self.vectors=[]
    def __call__(self,operator,rhs,*,M,rtol,atol,restart,maxiter):
        # Recompute A*v because the nonlinear Jacobian changes between Newton steps.
        # LGMRES stores both the operator basis and the preconditioned basis, so a
        # 30-column inner space crossed the patient memory reserve. Twelve columns
        # keep the same GMRES work ceiling: maxiter restart cycles of length restart.
        inner=min(12,int(restart));work=max(int(maxiter),1)*max(int(restart),1)
        return lgmres(operator,rhs,M=M,rtol=rtol,atol=atol,maxiter=max(1,(work+inner-1)//inner),
            inner_m=inner,outer_k=3,outer_v=self.vectors,store_outer_Av=False)


def dynamic_reference(rest,tets,faces,fixed,dt=1/240,rate=5.):
    from .p2_dynamic import QuadraticDynamic,CachedConsistentMass
    start=time.perf_counter();reference=QuadraticDynamic.__new__(QuadraticDynamic)
    b=reference.backend=ChunkedQuadraticStVK(rest,tets,faces,fixed,defer_runtime_buffers=True)
    reference.preconditioner=AuxiliarySpace(b,rest,tets,fixed,dt)
    reference.free=(reference.preconditioner.nodes[:,None]*3+np.arange(3)).ravel()
    reference.shape=reference.preconditioner.shape
    reference.pre=LinearOperator(reference.shape,matvec=reference.preconditioner.apply,dtype=float)
    b.allocate_runtime_buffers();b.mass_action=CachedConsistentMass(b)
    reference.full=np.zeros_like(b.rest);reference.direction=reference.full.copy()
    reference.dt=dt;reference.rate=rate;reference.u=np.zeros(len(reference.free));reference.v=reference.u.copy()
    reference.linear_solver=RecycledKrylov()
    reference.inertia=np.zeros_like(reference.full);reference.setup_seconds=time.perf_counter()-start
    return reference
