"""Matched full-space implicit Euler reference with reusable fused kernels."""
import hashlib,time
from pathlib import Path
import numpy as np
from scipy.sparse.linalg import LinearOperator,gmres,splu
from .fast_fem_kernels import FastStVK
from .fem_discretization import preconditioner_matrix,rigid_modes


def engine_digest():
    h=hashlib.sha256();folder=Path(__file__).parent
    for name in ('fast_fem_kernels.py','fem_discretization.py','fast_fem_solver.py'):
        h.update(name.encode());h.update((folder/name).read_bytes())
    return h.hexdigest()


class FullReference:
    def __init__(self,rest,tets,faces,fixed,dt=1/240,young=206000.,poisson=.45,density=1000.,rate=5.,preconditioner='amg',backend='cpu'):
        start=time.perf_counter();self.backend=FastStVK(rest,tets,faces,young,poisson);self.dt=dt;self.rate=rate;self.kind=preconditioner
        matrix,self.nodes,self.mass=preconditioner_matrix(self.backend,np.asarray(fixed),density,dt)
        self.free=(self.nodes[:,None]*3+np.arange(3)).ravel();self.massdt=np.repeat(self.mass[self.nodes],3)/dt**2
        self.matrix=matrix;self.preparation_components={}
        if preconditioner=='lu':
            self.factor=splu(matrix.tocsc());self.pre=LinearOperator(matrix.shape,matvec=self.factor.solve,dtype=float)
        elif preconditioner in ('amg','gpu_amg'):
            import pyamg
            self.factor=pyamg.smoothed_aggregation_solver(matrix,B=rigid_modes(rest[self.nodes]),max_coarse=100,max_levels=12,symmetry='symmetric')
            self.pre=self.factor.aspreconditioner(cycle='V')
        elif preconditioner=='gpu_diag':self.factor=None;diagonal=matrix.diagonal();self.pre=LinearOperator(matrix.shape,matvec=lambda v:v/diagonal,dtype=float)
        else:raise ValueError('Unknown preconditioner')
        self.u=np.zeros(len(self.free));self.v=self.u.copy();self.full=np.zeros_like(rest);self.direction=np.zeros_like(rest)
        self.gpu=None
        if backend=='gpu':
            from .gpu_fem_backend import GPUFEMTangent
            self.gpu=GPUFEMTangent(self.backend,self.free,self.massdt)
            self.gpu.set_diagonal(matrix.diagonal())
            if preconditioner=='gpu_amg':self.gpu.set_multigrid(self.factor)
            if preconditioner in ('gpu_diag','gpu_amg'):
                edges=np.sort(np.concatenate((faces[:,[0,1]],faces[:,[1,2]],faces[:,[2,0]])),axis=1)
                unique,counts=np.unique(edges,axis=0,return_counts=True);rim=np.unique(unique[counts==1])
                if np.any(~np.asarray(fixed)[rim]):raise ValueError('Resident PCG requires all pressure rim nodes fixed; use nonsymmetric GMRES for open moving rims')
        elif backend!='cpu':raise ValueError('Unknown backend')
        self.backend.evaluate(self.full,0.);self.backend.tangent(self.direction)
        self.setup_seconds=time.perf_counter()-start
    def equation(self,value,predictor,pressure_pa):
        self.full.ravel()[self.free]=value
        _,g,j=self.backend.evaluate(self.full,pressure_pa)
        residual=self.massdt*(value-predictor)+g.ravel()[self.free]
        # Same denominator as the original reference: inertial predictor + external load.
        # A separate pressure-only evaluation avoids conflating internal and external forces.
        from .xpbd_solver import _add_pressure_forces
        external=np.zeros_like(self.full);_add_pressure_forces(self.backend.rest+self.full,self.backend.faces,pressure_pa,-1.,external)
        denominator=max(float(np.linalg.norm(self.massdt*predictor+external.ravel()[self.free])),1e-8)
        return residual,float(np.linalg.norm(residual)/denominator),j
    def advance(self,pressure_pa,relative_tolerance=1e-6,absolute_tolerance=1e-11):
        start=time.perf_counter();previous=self.u.copy();predictor=previous+np.exp(-self.rate*self.dt)*self.dt*self.v;trial=previous.copy();matvecs=0;fallbacks=[]
        for iteration in range(18):
            residual,balance,j=self.equation(trial,predictor,pressure_pa)
            if not np.isfinite(residual).all() or not np.isfinite(j).all():raise FloatingPointError('Nonfinite full reference')
            if (balance<=relative_tolerance or np.linalg.norm(residual)<=absolute_tolerance) and float(j.min())>0:
                self.u=trial;self.v=(trial-previous)/self.dt
                return {'relative_residual':balance,'absolute_residual_N':float(np.linalg.norm(residual)),'minimum_jacobian':float(j.min()),'newton_iterations':iteration,'matvecs':matvecs,'resident_PCG_fallbacks':fallbacks,'wall_seconds':time.perf_counter()-start}
            if self.gpu is not None:self.gpu.update_state()
            def matvec(value):
                nonlocal matvecs
                matvecs+=1
                if self.gpu is not None:return self.gpu.matvec(value)
                self.direction.ravel()[self.free]=value
                return self.massdt*value+self.backend.tangent(self.direction).ravel()[self.free]
            operator=LinearOperator(self.matrix.shape,matvec=matvec,dtype=float)
            if self.gpu is not None and self.kind in ('gpu_diag','gpu_amg'):
                try:delta,count=self.gpu.solve(-residual);matvecs+=count
                except RuntimeError as exc:
                    if not ('Nonpositive curvature' in str(exc) or 'PCG iteration limit' in str(exc)):raise
                    fallbacks.append(str(exc));delta,info=gmres(operator,-residual,M=self.pre,rtol=1e-3,atol=0,restart=40,maxiter=20)
                    if info:raise RuntimeError('GPU-PCG and fallback GMRES both failed') from exc
                self.direction.ravel()[self.free]=delta
                true_linear=self.massdt*delta+self.backend.tangent(self.direction).ravel()[self.free]+residual
                if np.linalg.norm(true_linear)>5e-3*np.linalg.norm(residual):raise RuntimeError('GPU linear solve failed independent CPU residual check')
            else:
                delta,info=gmres(operator,-residual,M=self.pre,rtol=1e-3,atol=0,restart=40,maxiter=10)
                if info:raise RuntimeError(f'Full Newton GMRES did not converge ({info}, residual {balance})')
            fraction=1.
            while fraction>=1/4096:
                candidate=trial+fraction*delta;_,next_balance,next_j=self.equation(candidate,predictor,pressure_pa)
                if next_balance<balance and np.isfinite(next_j).all() and float(next_j.min())>0:break
                fraction*=.5
            if fraction<1/4096:raise RuntimeError('Full Newton line search failed')
            trial=candidate
        raise RuntimeError('Full Newton iteration limit')
    def displacement(self):
        result=np.zeros_like(self.full);result.ravel()[self.free]=self.u;return result
    def close(self):
        if self.gpu is not None:self.gpu.close()
