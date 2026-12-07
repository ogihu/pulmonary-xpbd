"""Analytic full-space StVK and follower-pressure tangent actions."""
import numpy as np


def prepare_state(rest,tets,points,young,poisson):
    dm=np.stack([rest[tets[:,i]]-rest[tets[:,0]] for i in (1,2,3)],axis=2)
    inv=np.linalg.inv(dm);vol=np.abs(np.linalg.det(dm))/6
    ds=np.stack([points[tets[:,i]]-points[tets[:,0]] for i in (1,2,3)],axis=2)
    f=ds@inv;e=(f.swapaxes(1,2)@f-np.eye(3))*.5
    mu=young/(2*(1+poisson));lam=young*poisson/((1+poisson)*(1-2*poisson))
    s=2*mu*e+lam*np.trace(e,axis1=1,axis2=2)[:,None,None]*np.eye(3)
    return inv,vol,f,s,mu,lam


def action(tets,faces,points,direction,state,pressure_pa,sign=-1.):
    inv,vol,f,s,mu,lam=state
    ds=np.stack([direction[tets[:,i]]-direction[tets[:,0]] for i in (1,2,3)],axis=2);df=ds@inv
    de=(df.swapaxes(1,2)@f+f.swapaxes(1,2)@df)*.5
    d_stress=2*mu*de+lam*np.trace(de,axis1=1,axis2=2)[:,None,None]*np.eye(3)
    dp=df@s+f@d_stress;local=vol[:,None,None]*(dp@inv.swapaxes(1,2));result=np.zeros_like(points)
    for j in range(3):np.add.at(result,tets[:,j+1],local[:,:,j])
    np.add.at(result,tets[:,0],-local.sum(axis=2))
    a,b,c=faces.T;ea=points[b]-points[a];eb=points[c]-points[a]
    da=direction[b]-direction[a];db=direction[c]-direction[a]
    df_pressure=sign*pressure_pa/6*(np.cross(da,eb)+np.cross(ea,db))
    for ids in (a,b,c):np.add.at(result,ids,-df_pressure)
    return result
