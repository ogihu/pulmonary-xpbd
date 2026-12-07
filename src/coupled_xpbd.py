"""Global solve of the linear XPBD KKT equations, using the primal Schur form.

x = y + W A^T lambda, A x + alpha lambda = 0, alpha=1/dt².
Thus (A^T A + M/dt²)x = (M/dt²)y. For linear elasticity this is
also the implicit FEM system. We explicitly acknowledge that equivalence;
this solver is not claimed as a novel algorithm or as PULSE prestress recovery.
"""
import numpy as np
from scipy.sparse import diags
from scipy.sparse.linalg import cg,LinearOperator
from .verified_linear import internal_force,reduced_stiffness


class CoupledLinearXPBD:
    def __init__(self,system,dt,rtol=1e-8,maxiter=5000):
        if dt<=0 or not np.isfinite(dt):raise ValueError('Invalid dt')
        if not np.isfinite(rtol) or rtol<=0 or maxiter<1:raise ValueError('Invalid solver tolerance/iteration limit')
        self.system=system;self.dt=dt;self.rtol=rtol;self.maxiter=maxiter
        self.k,self.free=reduced_stiffness(system)
        self.mass_dt=1/(system.inverse_mass[self.free]*dt*dt)
        self.matrix=self.k+diags(self.mass_dt)
        inverse=1/self.matrix.diagonal()
        self.preconditioner=LinearOperator(self.matrix.shape,matvec=lambda x:inverse*x)
        self.last_iterations=0;self.last_residual=float('inf')

    def step(self,u,velocity,force,retention=.99):
        previous=np.asarray(u).ravel();dt=self.dt
        predictor=previous+retention*dt*np.asarray(velocity).ravel()+dt*dt*self.system.inverse_mass*np.asarray(force).ravel()
        rhs=self.mass_dt*predictor[self.free];count=0
        def callback(_):
            nonlocal count
            count+=1
        solution,info=cg(self.matrix,rhs,x0=previous[self.free],M=self.preconditioner,
            rtol=self.rtol,atol=0,maxiter=self.maxiter,callback=callback)
        self.last_iterations=count
        self.last_residual=float(np.linalg.norm(self.matrix@solution-rhs)/max(np.linalg.norm(rhs),1e-30))
        if info!=0 or not np.isfinite(solution).all() or self.last_residual>max(10*self.rtol,1e-10):
            raise RuntimeError(f'Coupled XPBD did not converge: info={info}, residual={self.last_residual}')
        result=np.zeros_like(previous);result[self.free]=solution
        return result.reshape(-1,3),((result-previous)/dt).reshape(-1,3)

    def kkt_residuals(self,u,predictor):
        flat=np.asarray(u).ravel();a=self.system.rows;dofs=self.system.dofs
        constraints=np.einsum('nci,ni->nc',a,flat[dofs])
        multipliers=-self.dt*self.dt*constraints
        # A^T lambda = -dt² K u. Dirichlet DOFs are excluded from stationarity.
        stationarity=flat-np.asarray(predictor).ravel()+self.dt*self.dt*self.system.inverse_mass*internal_force(flat,dofs,a)
        scale=max(np.linalg.norm(np.asarray(predictor).ravel()[self.free]),1e-30)
        return {'stationarity_relative':float(np.linalg.norm(stationarity[self.free])/scale),
            'constraint_absolute':float(np.linalg.norm(constraints+multipliers/(self.dt*self.dt)))}
