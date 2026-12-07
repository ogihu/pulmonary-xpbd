"""Exact P2 StVK/follower polynomial projection with consistent-mass orthogonality."""
from itertools import permutations
import numpy as np
from scipy.sparse.linalg import LinearOperator,gmres
from .nonlinear_reduced import strain_vector
from .vtk_loader import MMHG_TO_PA


def mass_orthogonal_basis(backend,vectors):
    basis=[];mass_basis=[]
    for value in vectors:
        vector=np.asarray(value).ravel().copy();norm0=float(np.sqrt(max(np.dot(vector,backend.mass_action(vector.reshape(-1,3)).ravel()),0.)))
        for _ in range(2):
            for phi,mphi in zip(basis,mass_basis):vector-=phi*np.dot(mphi,vector)
        mv=backend.mass_action(vector.reshape(-1,3)).ravel();norm=float(np.sqrt(max(np.dot(vector,mv),0.)))
        if norm<=max(1e-20,1e-10*norm0):continue
        vector/=norm;mv/=norm;basis.append(vector);mass_basis.append(mv)
    if not basis:raise RuntimeError('Empty quadratic reduced basis')
    result=np.column_stack(basis);gram=result.T@np.column_stack(mass_basis)
    if np.linalg.norm(gram-np.eye(len(basis)))>1e-8:raise RuntimeError('Consistent-mass orthogonality failed')
    return result


def dynamic_load_vectors(reference,pressure_pa=10*MMHG_TO_PA,shifts=(1/240,1/960)):
    b=reference.backend;zero=np.zeros_like(b.rest);b.evaluate(zero,pressure_pa);force=b.external.ravel()[reference.free].copy();vectors=[]
    for dt in shifts:
        b.evaluate(zero,0.)
        def action(v):
            reference.direction.ravel()[reference.free]=v
            return (b.tangent(reference.direction)+b.mass_action(reference.direction)/dt**2).ravel()[reference.free].copy()
        solver=getattr(reference,'linear_solver',gmres)
        result,info=solver(LinearOperator(reference.shape,matvec=action,dtype=float),force,M=reference.pre,rtol=1e-8,atol=0,restart=50,maxiter=30)
        if info:raise RuntimeError('P2 dynamic basis vector solve failed')
        value=np.zeros_like(zero);value.ravel()[reference.free]=result;vectors.append(value)
    return vectors


def polynomial(backend,shapes,pressure_pa=10*MMHG_TO_PA):
    rank=shapes.shape[1];phi=shapes.reshape(-1,3,rank);mu=backend.mu;lam=backend.lam
    d=np.diag([2*mu]*3+[mu]*3);d[:3,:3]+=lam;chol=np.linalg.cholesky(d).T
    k=np.zeros((rank,rank));cubic=np.zeros((rank,)*3);quartic=np.zeros((rank,)*4)
    for start in range(0,len(backend.cells),64):
        ids=backend.cells[start:start+64];grad=np.einsum('qnr,era->eqna',backend.derivatives,backend.gl[start:start+64])
        g=np.einsum('enis,eqna->eqsia',phi[ids],grad).reshape(-1,rank,3,3)
        volume=(backend.volume[start:start+64,None]*backend.weights[None,:]).ravel()
        linear=strain_vector((g+g.swapaxes(-1,-2))*.5).transpose(0,2,1)
        products=.5*np.einsum('eria,esib->ersab',g,g);quadratic=strain_vector(products).transpose(0,3,1,2)
        quadratic=(quadratic+quadratic.swapaxes(-1,-2))*.5
        a=np.einsum('ab,ebj->eaj',chol,linear)*np.sqrt(volume)[:,None,None]
        b=np.einsum('ab,ebjk->eajk',chol,quadratic)*np.sqrt(volume)[:,None,None,None]
        aa=a.reshape(-1,rank);bb=b.reshape(-1,rank*rank)
        k+=aa.T@aa;cubic+=(aa.T@bb).reshape((rank,)*3);quartic+=.5*(bb.T@bb).reshape((rank,)*4)
    cubic=sum(cubic.transpose(order) for order in permutations(range(3)))/6
    quartic=sum(quartic.transpose(order) for order in permutations(range(4)))/24
    f0=np.zeros(rank);f1=np.zeros((rank,rank));f2=np.zeros((rank,)*3)
    for start in range(0,len(backend.faces),256):
        faces=backend.faces[start:start+256];p=backend.rest[faces];v=phi[faces]
        tr=np.einsum('qn,fna->fqa',backend.face_derivatives[:,:,0],p)
        ts=np.einsum('qn,fna->fqa',backend.face_derivatives[:,:,1],p)
        pr=np.einsum('qn,fnar->fqra',backend.face_derivatives[:,:,0],v);ps=np.einsum('qn,fnar->fqra',backend.face_derivatives[:,:,1],v)
        total=np.einsum('qn,fnai->fqai',backend.face_n,v)
        n0=np.cross(tr,ts);n1=np.cross(pr,ts[:,:,None,:])+np.cross(tr[:,:,None,:],ps)
        n2=np.cross(pr[:,:,:,None,:],ps[:,:,None,:,:]);weight=-pressure_pa*backend.face_weights
        f0+=np.einsum('q,fqai,fqa->i',weight,total,n0)
        f1+=np.einsum('q,fqai,fqja->ij',weight,total,n1)
        f2+=np.einsum('q,fqai,fqjka->ijk',weight,total,n2)
    return {'k':k,'cubic':cubic,'quartic':quartic,'f0':f0,'f1':f1,'f2':f2}
