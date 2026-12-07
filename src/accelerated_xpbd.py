"""Safeguarded Anderson acceleration of unchanged scalar XPBD constraints.

Both position and multiplier states are retained. A dual-energy line search
accepts acceleration only along a descent direction; compliance remains ONE.
This is a linear control solver, not a nonlinear tissue/runtime claim.
"""
import time
import numpy as np
from numba import njit
from .verified_linear import internal_force


@njit(cache=True)
def sweep(u,multipliers,dofs,rows,inverse,dt,count,offset):
    alpha=1/dt**2
    for iteration in range(count):
        for seq in range(len(dofs)):
            e=seq if (iteration+offset)%2==0 else len(dofs)-1-seq
            for c in range(rows.shape[1]):
                value=0.;denominator=alpha
                for j in range(dofs.shape[1]):
                    g=rows[e,c,j];value+=g*u[dofs[e,j]];denominator+=inverse[dofs[e,j]]*g*g
                delta=(-value-alpha*multipliers[e,c])/denominator
                for j in range(dofs.shape[1]):u[dofs[e,j]]+=inverse[dofs[e,j]]*rows[e,c,j]*delta
                multipliers[e,c]+=delta


@njit(cache=True)
def multiply_a(u,dofs,rows):
    out=np.zeros((len(dofs),rows.shape[1]))
    for e in range(len(dofs)):
        for c in range(rows.shape[1]):
            for j in range(dofs.shape[1]):out[e,c]+=rows[e,c,j]*u[dofs[e,j]]
    return out


@njit(cache=True)
def multiply_at(value,dofs,rows,ndof):
    out=np.zeros(ndof)
    for e in range(len(dofs)):
        for c in range(rows.shape[1]):
            for j in range(dofs.shape[1]):out[dofs[e,j]]+=rows[e,c,j]*value[e,c]
    return out


def solve(system,predictor,dt,rtol=1e-5,max_sweeps=4096,depth=5,block=4,max_seconds=600):
    if dt<=0 or rtol<=0 or depth<1 or block<1:raise ValueError('Invalid acceleration controls')
    predictor=np.asarray(predictor).ravel().copy();predictor[~system.free]=0;u=predictor.copy()
    multipliers=np.zeros((len(system.dofs),system.rows.shape[1]));alpha=1/dt**2
    massdt=np.zeros_like(predictor);massdt[system.free]=alpha/system.inverse_mass[system.free]
    denominator=max(float(np.linalg.norm((massdt*predictor)[system.free])),1e-30)
    xs=[];fs=[];history=[];accepted=rejected=0;start=time.perf_counter();iterations=0;relative=float('inf')
    for offset in range(0,max_sweeps,block):
        previous=multipliers.ravel().copy();count=min(block,max_sweeps-offset)
        sweep(u,multipliers,system.dofs,system.rows,system.inverse_mass,dt,count,offset);iterations+=count
        current=multipliers.ravel();difference=current-previous;xs.append(previous);fs.append(difference.copy())
        if len(xs)>depth+1:xs.pop(0);fs.pop(0)
        if len(xs)>1:
            dx=np.column_stack([xs[i+1]-xs[i] for i in range(len(xs)-1)])
            df=np.column_stack([fs[i+1]-fs[i] for i in range(len(fs)-1)])
            gram=df.T@df;rhs=df.T@difference;values,vectors=np.linalg.eigh(gram);keep=values>max(float(values.max())*1e-12,1e-60)
            if np.any(keep):
                gamma=vectors[:,keep]@((vectors[:,keep].T@rhs)/values[keep]);direction=-((dx+df)@gamma)
                transposed=multiply_at(direction.reshape(multipliers.shape),system.dofs,system.rows,len(u))
                dual_gradient=multiply_a(u,system.dofs,system.rows).ravel()+alpha*current
                curvature=float(np.dot(system.inverse_mass*transposed,transposed)+alpha*np.dot(direction,direction))
                descent=float(np.dot(dual_gradient,direction));fraction=min(1.,-descent/curvature) if curvature>0 and descent<0 else 0.
                if np.isfinite(fraction) and fraction>1e-12:
                    multipliers=(current+fraction*direction).reshape(multipliers.shape)
                    u=predictor+system.inverse_mass*multiply_at(multipliers,system.dofs,system.rows,len(u));accepted+=1
                else:rejected+=1
        residual=internal_force(u,system.dofs,system.rows)+massdt*(u-predictor)
        relative=float(np.linalg.norm(residual[system.free])/denominator)
        if not np.isfinite(relative):raise FloatingPointError('Nonfinite accelerated XPBD')
        if iterations%32==0 or relative<=rtol:history.append({'sweeps':iterations,'relative_force_residual':relative,'wall_seconds':time.perf_counter()-start})
        if relative<=rtol or time.perf_counter()-start>=max_seconds:break
    return u,{'converged':relative<=rtol,'relative_force_residual':relative,'sweeps':iterations,'accelerations_accepted':accepted,
        'accelerations_rejected':rejected,'wall_seconds':time.perf_counter()-start,'history':history,
        'compliance':1.,'constitutive_or_stiffness_retuned':False,'nonlinear_validation':False}
