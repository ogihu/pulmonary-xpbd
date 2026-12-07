"""Independent six-node wedge elasticity, 3 triangle x 2 axial Gauss points.

Preserves PULSE connectivity. This is not a claim of ANSYS element/prestress
equivalence: geometric nonlinearity and the original integration settings remain
unavailable. Used to isolate tetrahedralization from load/reference discrepancies.
"""
import numpy as np
from .verified_linear import LinearSystem


def prepare_wedges(rest,wedges,young_pa,poisson,density,fixed):
    rest=np.asarray(rest,dtype=float);wedges=np.asarray(wedges,dtype=np.int64)
    mu=young_pa/(2*(1+poisson));lam=young_pa*poisson/((1+poisson)*(1-2*poisson))
    d=np.diag([2*mu]*3+[mu]*3);d[:3,:3]+=lam
    chol=np.linalg.cholesky(d).T
    rows=[];volumes=np.zeros(len(wedges));sign=None
    for r,s in ((1/6,1/6),(2/3,1/6),(1/6,2/3)):
        for t in (-1/np.sqrt(3),1/np.sqrt(3)):
            tri=np.array([1-r-s,r,s]);dr=np.array([-1,1,0]);ds=np.array([-1,0,1])
            dn=np.vstack([np.column_stack([dr*(1-t)/2,ds*(1-t)/2,-tri/2]),
                          np.column_stack([dr*(1+t)/2,ds*(1+t)/2,tri/2])])
            jac=np.einsum('nki,kj->nij',rest[wedges],dn)
            det=np.linalg.det(jac)
            if np.any(np.abs(det)<1e-18):raise ValueError('Degenerate wedge')
            if sign is None:sign=np.sign(det)
            elif np.any(sign!=np.sign(det)):raise ValueError('Folded wedge')
            grad=np.einsum('ki,nij->nkj',dn,np.linalg.inv(jac))
            weight=np.abs(det)/6;volumes+=weight
            b=np.zeros((len(wedges),6,18))
            for node in range(6):
                gx,gy,gz=grad[:,node,:].T;j=node*3
                b[:,0,j]=gx;b[:,1,j+1]=gy;b[:,2,j+2]=gz
                b[:,3,j]=gy;b[:,3,j+1]=gx
                b[:,4,j+1]=gz;b[:,4,j+2]=gy
                b[:,5,j]=gz;b[:,5,j+2]=gx
            rows.append(np.sqrt(weight)[:,None,None]*np.einsum('ij,njk->nik',chol,b))
    mass=np.zeros(len(rest))
    for node in range(6):np.add.at(mass,wedges[:,node],density*volumes/6)
    if np.any(mass<=0):raise ValueError('Unconnected node')
    inverse=np.repeat(1/mass,3);inverse[np.asarray(fixed).ravel()]=0
    dofs=(3*wedges[:,:,None]+np.arange(3)).reshape(-1,18)
    return LinearSystem(rest,wedges,dofs,np.ascontiguousarray(np.concatenate(rows,axis=1)),volumes,inverse)
