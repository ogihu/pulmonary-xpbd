"""Full-space implicit Euler using the exact consistent quadratic mass."""
import time
import numpy as np
from numba import njit
from scipy.sparse.linalg import LinearOperator,gmres
from .p2_reference import QuadraticReference


@njit(cache=True)
def mass_from_reference_matrix(cells,volume,local,density,value):
    out=np.zeros_like(value)
    for e in range(len(cells)):
        scale=density*volume[e]
        for i in range(10):
            for a in range(3):
                total=0.
                for j in range(10):total+=local[i,j]*value[cells[e,j],a]
                out[cells[e,i],a]+=scale*total
    return out


class CachedConsistentMass:
    """Same degree-four integral, contracted once on the reference tetrahedron."""
    def __init__(self,backend):
        self.cells=backend.cells;self.volume=backend.volume
        self.local=backend.n.T@(backend.weights[:,None]*backend.n)
    def __call__(self,value,density=1000.):
        return mass_from_reference_matrix(self.cells,self.volume,self.local,density,value)


class QuadraticDynamic(QuadraticReference):
    def __init__(self,*args,dt=1/240,rate=5.,**kwargs):
        super().__init__(*args,**kwargs);self.dt=dt;self.rate=rate
        # Mass is linear and geometry is affine: cache the exact reference
        # integral instead of repeating 14-point quadrature in every GMRES call.
        self.backend.mass_action=CachedConsistentMass(self.backend)
        self.u=np.zeros(len(self.free));self.v=self.u.copy();self.inertia=np.zeros_like(self.full)
    def displacement(self):
        value=np.zeros_like(self.full);value.ravel()[self.free]=self.u;return value
    def advance(self,pressure,*,force_rtol=1e-7,force_atol_N=1e-12):
        if not np.isfinite([force_rtol,force_atol_N]).all() or min(force_rtol,force_atol_N)<=0:
            raise ValueError('Force tolerances must be positive and finite')
        b=self.backend;previous=self.u.copy();predictor=previous+np.exp(-self.rate*self.dt)*self.dt*self.v;value=previous.copy();start=time.perf_counter();matvecs=0
        solver=getattr(self,'linear_solver',gmres)
        def equation(x):
            self.full.ravel()[self.free]=x;_,gradient,j=b.evaluate(self.full,pressure)
            self.inertia[:]=0;self.inertia.ravel()[self.free]=x-predictor
            inertial=b.mass_action(self.inertia)/self.dt**2;residual=(gradient+inertial).ravel()[self.free].copy()
            # Normalize by the forces in the actual equilibrium equation.
            # M*predictor/dt^2 grows under time refinement even when the applied
            # forces do not; using it would silently weaken the Newton tolerance.
            scale=float(np.linalg.norm(inertial.ravel()[self.free])+np.linalg.norm(b.external.ravel()[self.free]))
            return residual,float(np.linalg.norm(residual)/max(scale,1e-8)),j
        for iteration in range(35):
            residual,norm,j=equation(value)
            if not np.isfinite(residual).all() or not np.isfinite(j).all():raise FloatingPointError('Nonfinite P2 dynamics')
            if (norm<=force_rtol or np.linalg.norm(residual)<=force_atol_N) and j.min()>0:
                self.u=value;self.v=(value-previous)/self.dt
                return {'relative_force_residual':norm,'absolute_force_residual_N':float(np.linalg.norm(residual)),
                    'minimum_quadrature_jacobian':float(j.min()),'newton_iterations':iteration,'matvecs':matvecs,'wall_seconds':time.perf_counter()-start,
                    'force_rtol':force_rtol,'force_atol_N':force_atol_N,
                    'residual_normalization':'norm(external_force)+norm(inertial_force), free DOFs; 1e-8 N floor'}
            def action(v):
                nonlocal matvecs
                matvecs+=1;self.direction.ravel()[self.free]=v
                return (b.tangent(self.direction)+b.mass_action(self.direction)/self.dt**2).ravel()[self.free].copy()
            delta,info=solver(LinearOperator(self.shape,matvec=action,dtype=float),-residual,M=self.pre,rtol=1e-3,atol=0,restart=50,maxiter=20)
            if info:raise RuntimeError('P2 dynamic linear solve failed')
            fraction=1.
            while fraction>=1/8192:
                trial=value+fraction*delta;next_residual,next_norm,next_j=equation(trial)
                # The normalization contains the current inertial force and can
                # shrink rapidly during unloading. It is a convergence measure,
                # not a merit function for accepting Newton updates.
                if np.linalg.norm(next_residual)<np.linalg.norm(residual) and np.isfinite(next_j).all() and next_j.min()>0:break
                fraction*=.5
            if fraction<1/8192:raise RuntimeError(f'P2 dynamic line search failed: iteration={iteration}, pressure={pressure}, relative_residual={norm}, absolute_residual_N={np.linalg.norm(residual)}, trial_relative_residual={next_norm}')
            value=trial
        raise RuntimeError('P2 dynamic Newton limit')
