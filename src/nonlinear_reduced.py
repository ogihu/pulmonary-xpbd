"""Exact projected StVK polynomial energy and current-area pressure.

Geometric nonlinearity is supported; StVK is an engineering constitutive model,
not calibrated arterial tissue. A reduced solution still requires full-space
residual and deformation-range checks before activation in a patient runtime.
"""
from itertools import permutations
import numpy as np


def physics_recipe_digest():
    from pathlib import Path
    import hashlib
    folder=Path(__file__).resolve().parent;digest=hashlib.sha256()
    for name in ('patient_problem.py','patient_reduced.py','verified_linear.py','vtk_loader.py',
                 'nonlinear_reduced.py','nonlinear_tangent.py','patient_nonlinear_reference.py',
                 'enrich_nonlinear.py','nonlinear_transient_audit.py'):
        digest.update(name.encode());digest.update((folder/name).read_bytes())
    return digest.hexdigest()


def strain_vector(e):
    return np.stack((e[...,0,0],e[...,1,1],e[...,2,2],2*e[...,0,1],2*e[...,1,2],2*e[...,0,2]),axis=-1)


def polynomial_model(rest,tets,shapes,young,poisson,pressure_faces,pressure_pa,sign=-1.):
    rank=shapes.shape[1];phi=shapes.reshape(len(rest),3,rank)
    dm=np.stack([rest[tets[:,i]]-rest[tets[:,0]] for i in (1,2,3)],axis=2)
    inv=np.linalg.inv(dm);volume=np.abs(np.linalg.det(dm))/6
    mu=young/(2*(1+poisson));lam=young*poisson/((1+poisson)*(1-2*poisson))
    d=np.diag([2*mu]*3+[mu]*3);d[:3,:3]+=lam;chol=np.linalg.cholesky(d).T
    k=np.zeros((rank,rank));cubic=np.zeros((rank,rank,rank));quartic=np.zeros((rank,)*4)
    for start in range(0,len(tets),512):
        ids=tets[start:start+512];p=phi[ids];ds=np.stack([p[:,i]-p[:,0] for i in (1,2,3)],axis=2)
        g=np.einsum('eakr,ekb->erab',ds,inv[start:start+512])
        linear=strain_vector((g+g.swapaxes(-1,-2))*.5).transpose(0,2,1)
        products=.5*np.einsum('eria,esib->ersab',g,g)
        quadratic=strain_vector(products).transpose(0,3,1,2)
        quadratic=(quadratic+quadratic.swapaxes(-1,-2))*.5
        a=np.einsum('ab,ebj->eaj',chol,linear)*np.sqrt(volume[start:start+512])[:,None,None]
        b=np.einsum('ab,ebjk->eajk',chol,quadratic)*np.sqrt(volume[start:start+512])[:,None,None,None]
        aa=a.reshape(-1,rank);bb=b.reshape(-1,rank*rank)
        k+=aa.T@aa;cubic+=(aa.T@bb).reshape((rank,)*3);quartic+=.5*(bb.T@bb).reshape((rank,)*4)
    cubic=sum(cubic.transpose(order) for order in permutations(range(3)))/6
    quartic=sum(quartic.transpose(order) for order in permutations(range(4)))/24
    f=pressure_faces;edge_a=rest[f[:,1]]-rest[f[:,0]];edge_b=rest[f[:,2]]-rest[f[:,0]]
    pa=phi[f[:,1]]-phi[f[:,0]];pb=phi[f[:,2]]-phi[f[:,0]];total=phi[f].sum(axis=1)
    normal0=np.cross(edge_a,edge_b)
    normal1=np.cross(pa.transpose(0,2,1),edge_b[:,None,:])+np.cross(edge_a[:,None,:],pb.transpose(0,2,1))
    normal2=np.cross(pa.transpose(0,2,1)[:,:,None,:],pb.transpose(0,2,1)[:,None,:,:])
    scale=sign*pressure_pa/6
    f0=scale*np.einsum('fai,fa->i',total,normal0)
    f1=scale*np.einsum('fai,fja->ij',total,normal1)
    f2=scale*np.einsum('fai,fjka->ijk',total,normal2)
    return {'k':k,'cubic':cubic,'quartic':quartic,'f0':f0,'f1':f1,'f2':f2}


def evaluate(q,model):
    k,t,u=model['k'],model['cubic'],model['quartic']
    energy=.5*q@k@q+np.einsum('ijk,i,j,k',t,q,q,q)+np.einsum('ijkl,i,j,k,l',u,q,q,q,q)
    gradient=k@q+3*np.einsum('ijk,j,k->i',t,q,q)+4*np.einsum('ijkl,j,k,l->i',u,q,q,q)
    hessian=k+6*np.einsum('ijk,k->ij',t,q)+12*np.einsum('ijkl,k,l->ij',u,q,q)
    pressure=model['f0']+model['f1']@q+np.einsum('ijk,j,k->i',model['f2'],q,q)
    tangent=model['f1']+np.einsum('ijk,k->ij',model['f2']+model['f2'].swapaxes(1,2),q)
    return energy,gradient,hessian,pressure,tangent


def step(q,v,scale,model,dt,rate,max_iterations=30):
    predictor=q+np.exp(-rate*dt)*dt*v;value=q.copy()
    def equation(x):
        _,g,h,f,j=evaluate(x,model)
        return x-predictor+dt**2*(g-scale*f),np.eye(len(q))+dt**2*(h-scale*j)
    for iteration in range(max_iterations):
        residual,tangent=equation(value);norm=np.linalg.norm(residual)
        if norm<1e-11*max(np.linalg.norm(value),np.linalg.norm(predictor),1e-8):return value,(value-q)/dt,iteration
        delta=np.linalg.solve(tangent,-residual);fraction=1.
        while fraction>1e-7:
            trial=value+fraction*delta
            if np.linalg.norm(equation(trial)[0])<norm:break
            fraction*=.5
        if fraction<=1e-7:raise RuntimeError('Nonlinear projected solve line search failed')
        value=trial
    raise RuntimeError('Nonlinear projected solve did not converge')


def full_energy_gradient(rest,tets,points,young,poisson):
    dm=np.stack([rest[tets[:,i]]-rest[tets[:,0]] for i in (1,2,3)],axis=2);inv=np.linalg.inv(dm);vol=np.abs(np.linalg.det(dm))/6
    ds=np.stack([points[tets[:,i]]-points[tets[:,0]] for i in (1,2,3)],axis=2);f=ds@inv
    strain=(f.swapaxes(1,2)@f-np.eye(3))*.5
    mu=young/(2*(1+poisson));lam=young*poisson/((1+poisson)*(1-2*poisson));trace=np.trace(strain,axis1=1,axis2=2)
    energy=float(np.sum(vol*(mu*np.sum(strain**2,axis=(1,2))+.5*lam*trace**2)))
    stress=f@(2*mu*strain+lam*trace[:,None,None]*np.eye(3));g=vol[:,None,None]*(stress@inv.swapaxes(1,2))
    gradient=np.zeros_like(points)
    for j in range(3):np.add.at(gradient,tets[:,j+1],g[:,:,j])
    np.add.at(gradient,tets[:,0],-g.sum(axis=2))
    return energy,gradient,np.linalg.det(f)
