"""Nested tetrahedral refinement and block sparse linear preconditioning."""
import numpy as np
from numba import njit
from scipy.sparse import bsr_matrix
from .vtk_loader import _oriented_boundary_faces


def refine(rest,tets,faces,fixed):
    pairs=np.array([[0,1],[0,2],[0,3],[1,2],[1,3],[2,3]])
    raw=np.sort(tets[:,pairs].reshape(-1,2),axis=1);edges,which=np.unique(raw,axis=0,return_inverse=True);mid=which.reshape(-1,6)+len(rest)
    a,b,c,d,e,f=mid.T;v0,v1,v2,v3=tets.T
    children=np.stack([np.c_[v0,a,b,c],np.c_[a,v1,d,e],np.c_[b,d,v2,f],np.c_[c,e,f,v3],
        np.c_[a,b,c,f],np.c_[a,b,d,f],np.c_[a,c,e,f],np.c_[a,d,e,f]],axis=1).reshape(-1,4)
    points=np.vstack((rest,rest[edges].mean(axis=1)));blocks=children.reshape(-1,8,4)
    diagonal=np.argmin(np.stack((np.sum((points[a]-points[f])**2,axis=1),np.sum((points[b]-points[e])**2,axis=1),np.sum((points[c]-points[d])**2,axis=1)),axis=1),axis=1)
    middle_b=np.stack((np.c_[b,e,a,c],np.c_[b,e,c,f],np.c_[b,e,f,d],np.c_[b,e,d,a]),axis=1)
    middle_c=np.stack((np.c_[c,d,a,b],np.c_[c,d,b,f],np.c_[c,d,f,e],np.c_[c,d,e,a]),axis=1)
    blocks[diagonal==1,4:]=middle_b[diagonal==1];blocks[diagonal==2,4:]=middle_c[diagonal==2]
    lookup={tuple(edge):len(rest)+i for i,edge in enumerate(edges)}
    boundary=_oriented_boundary_faces(rest,tets);caps=boundary[np.all(fixed[boundary],axis=1)]
    cap_edges={tuple(sorted((int(face[i]),int(face[j])))) for face in caps for i,j in ((0,1),(0,2),(1,2))}
    refined_fixed=np.r_[fixed,np.array([tuple(edge) in cap_edges for edge in edges])]
    pressure=[]
    for x,y,z in faces:
        xy=lookup[tuple(sorted((int(x),int(y))))];yz=lookup[tuple(sorted((int(y),int(z))))];zx=lookup[tuple(sorted((int(z),int(x))))]
        pressure.extend(((x,xy,zx),(xy,y,yz),(zx,yz,z),(xy,yz,zx)))
    return points,children,np.asarray(pressure,dtype=np.int64).reshape(-1,3),refined_fixed,edges


@njit(cache=True)
def fill_blocks(tets,inv,vol,mu,lam,pair_ids,values):
    grad=np.empty((4,3))
    for e in range(len(tets)):
        for axis in range(3):
            grad[0,axis]=0.
            for k in range(3):grad[k+1,axis]=inv[e,k,axis];grad[0,axis]-=inv[e,k,axis]
        for i in range(4):
            for j in range(4):
                block=pair_ids[e,i*4+j]
                if block<0:continue
                dot=0.
                for axis in range(3):dot+=grad[i,axis]*grad[j,axis]
                for a in range(3):
                    for b in range(3):values[block,a,b]+=vol[e]*(lam*grad[i,a]*grad[j,b]+mu*grad[i,b]*grad[j,a]+(mu*dot if a==b else 0.))


def preconditioner_matrix(backend,fixed,density,dt):
    nodes=np.flatnonzero(~fixed);mapping=np.full(len(fixed),-1,dtype=np.int64);mapping[nodes]=np.arange(len(nodes));local=mapping[backend.tets]
    row=np.repeat(local,4,axis=1).ravel();column=np.tile(local,(1,4)).ravel();valid=(row>=0)&(column>=0)
    keys=row[valid]*len(nodes)+column[valid];unique,inverse=np.unique(keys,return_inverse=True)
    pair_ids=np.full(len(row),-1,dtype=np.int32);pair_ids[valid]=inverse.astype(np.int32)
    del row,column,keys,inverse,valid
    indices=(unique%len(nodes)).astype(np.int32);row_ids=unique//len(nodes);indptr=np.r_[0,np.cumsum(np.bincount(row_ids,minlength=len(nodes)))].astype(np.int32)
    values=np.zeros((len(unique),3,3));fill_blocks(backend.tets,backend.inv,backend.vol,backend.mu,backend.lam,pair_ids.reshape(-1,16),values)
    mass=np.zeros(len(fixed))
    for j in range(4):np.add.at(mass,backend.tets[:,j],density*backend.vol/4)
    if np.any(mass<=0):raise ValueError('Nonpositive node mass')
    diagonal=np.flatnonzero(row_ids==indices)
    for axis in range(3):values[diagonal,axis,axis]+=mass[nodes]/dt**2
    matrix=bsr_matrix((values,indices,indptr),shape=(len(nodes)*3,len(nodes)*3)).tocsr()
    return matrix,nodes,mass


def rigid_modes(points):
    x=points-points.mean(axis=0);x/=max(float(np.linalg.norm(x,axis=1).max()),1e-15);b=np.zeros((len(x),3,6))
    for j in range(3):b[:,j,j]=1
    b[:,1,3]=-x[:,2];b[:,2,3]=x[:,1];b[:,0,4]=x[:,2];b[:,2,4]=-x[:,0];b[:,0,5]=-x[:,1];b[:,1,5]=x[:,0]
    return b.reshape(-1,6)
