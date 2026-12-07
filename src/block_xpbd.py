"""Six strain constraints solved jointly per element; no stiffness retuning.

The matrix is the exact XPBD local denominator A W A^T + I/dt². This is a
numerical projector change, not a new constitutive or prestress model.
"""
import numpy as np
from numba import njit


def prepare_blocks(system,dt):
    if not np.isfinite(dt) or dt<=0:raise ValueError('Positive finite time step required')
    a=system.rows
    weighted=a*system.inverse_mass[system.dofs][:,None,:]
    matrix=np.einsum('nci,ndi->ncd',weighted,a)
    matrix+=np.eye(a.shape[1])[None,:,:]/dt**2
    return np.ascontiguousarray(np.linalg.inv(matrix))


@njit(cache=True)
def project_block(u,dofs,rows,inverse,dt,iterations,blocks):
    count=rows.shape[1];width=dofs.shape[1];alpha=1/(dt*dt)
    multipliers=np.zeros((len(dofs),count));rhs=np.zeros(count);delta=np.zeros(count)
    for iteration in range(iterations):
        for seq in range(len(dofs)):
            e=seq if iteration%2==0 else len(dofs)-1-seq
            for c in range(count):
                value=0.
                for j in range(width):value+=rows[e,c,j]*u[dofs[e,j]]
                rhs[c]=-value-alpha*multipliers[e,c]
            for c in range(count):
                value=0.
                for k in range(count):value+=blocks[e,c,k]*rhs[k]
                delta[c]=value
            for j in range(width):
                value=0.
                for c in range(count):value+=rows[e,c,j]*delta[c]
                index=dofs[e,j];u[index]+=inverse[index]*value
            for c in range(count):multipliers[e,c]+=delta[c]
    return u


def implicit_step_block(system,u,velocity,force,dt,iterations=40,retention=.98,blocks=None):
    if iterations<1:raise ValueError('At least one iteration required')
    if blocks is None:blocks=prepare_blocks(system,dt)
    previous=np.asarray(u).ravel()
    predictor=previous+retention*dt*np.asarray(velocity).ravel()
    predictor[~system.free]=0
    predicted=predictor+dt*dt*system.inverse_mass*np.asarray(force).ravel()
    updated=project_block(predicted,system.dofs,system.rows,system.inverse_mass,dt,iterations,blocks)
    updated[~system.free]=0
    return updated.reshape(-1,3),((updated-previous)/dt).reshape(-1,3)
