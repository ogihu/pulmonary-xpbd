"""Quadratic full-FEM Newton solve, P1 refined-grid preconditioning only."""
import time
import numpy as np
from scipy.sparse.linalg import LinearOperator,gmres,splu
from .p2_fem import QuadraticStVK
from .low_memory_preconditioner import build
from .fem_discretization import rigid_modes


class QuadraticReference:
    def __init__(self,rest,tets,faces,fixed):
        start=time.perf_counter();self.backend=QuadraticStVK(rest,tets,faces,fixed,defer_runtime_buffers=True)
        b=self.backend;matrix,nodes,_=build(b.rest,b.linear_cells,b.fixed)
        self.free=(nodes[:,None]*3+np.arange(3)).ravel();self.shape=matrix.shape
        if len(nodes)<5000:
            self.preconditioner=splu(matrix.tocsc());self.pre=LinearOperator(matrix.shape,matvec=self.preconditioner.solve,dtype=float)
        else:
            import pyamg
            # Same block entries and residual. Unsmoothed aggregation avoids the
            # extra Jacobi matrix copy; the nonlinear residual gate is unchanged.
            self.preconditioner=pyamg.smoothed_aggregation_solver(matrix,B=rigid_modes(b.rest[nodes]),max_coarse=100,symmetry='symmetric',smooth=None)
            self.pre=self.preconditioner.aspreconditioner()
        b.allocate_runtime_buffers()
        self.full=np.zeros_like(b.rest);self.direction=self.full.copy();self.setup_seconds=time.perf_counter()-start
    def solve(self,pressure,initial=None):
        start=time.perf_counter();b=self.backend;value=np.zeros(len(self.free)) if initial is None else initial.ravel()[self.free].copy();matvecs=0
        def equation(x):
            self.full.ravel()[self.free]=x;_,g,j=b.evaluate(self.full,pressure)
            residual=g.ravel()[self.free].copy();denominator=max(float(np.linalg.norm(b.external.ravel()[self.free])),1e-8)
            return residual,float(np.linalg.norm(residual)/denominator),j
        for iteration in range(35):
            residual,norm,j=equation(value)
            if not np.isfinite(residual).all() or not np.isfinite(j).all():raise FloatingPointError('Nonfinite quadratic reference')
            if (norm<=1e-7 or np.linalg.norm(residual)<=1e-12) and j.min()>0:
                self.full.ravel()[self.free]=value
                return self.full.copy(),{'relative_force_residual':norm,'minimum_quadrature_jacobian':float(j.min()),'newton_iterations':iteration,'matvecs':matvecs,'wall_seconds':time.perf_counter()-start}
            def action(v):
                nonlocal matvecs
                matvecs+=1;self.direction.ravel()[self.free]=v
                return b.tangent(self.direction).ravel()[self.free].copy()
            delta,info=gmres(LinearOperator(self.shape,matvec=action,dtype=float),-residual,M=self.pre,rtol=1e-3,atol=0,restart=50,maxiter=20)
            if info:raise RuntimeError(f'P2 Newton linear solve did not converge ({info})')
            fraction=1.
            while fraction>=1/8192:
                trial=value+fraction*delta;_,next_norm,next_j=equation(trial)
                if next_norm<norm and np.isfinite(next_j).all() and next_j.min()>0:break
                fraction*=.5
            if fraction<1/8192:raise RuntimeError('P2 Newton line search failed')
            value=trial
        raise RuntimeError('P2 Newton iteration limit')


def prolong(coarse,displacement,fine):
    from .p2_elements import shape
    result=np.zeros_like(fine.rest)
    dm=np.stack([coarse.original_rest[coarse.corners[:,i]]-coarse.original_rest[coarse.corners[:,0]] for i in (1,2,3)],axis=2);inverse=np.linalg.inv(dm)
    for start in range(0,len(fine.cells),2048):
        stop=min(start+2048,len(fine.cells));parents=np.arange(start,stop)//8
        delta=fine.rest[fine.cells[start:stop]]-coarse.original_rest[coarse.corners[parents,0]][:,None,:]
        local=np.einsum('eab,enb->ena',inverse[parents],delta);bary=np.concatenate((1-local.sum(axis=-1,keepdims=True),local),axis=-1)
        n,_=shape(bary);values=np.einsum('eni,eia->ena',n,displacement[coarse.cells[parents]])
        result[fine.cells[start:stop]]=values
    return result
