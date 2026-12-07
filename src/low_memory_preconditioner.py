"""Exact P1 block assembly without the global 16-per-tet inverse-index arrays."""
import numpy as np
from numba import njit
from scipy.sparse import coo_matrix,bsr_matrix


@njit(cache=True)
def locate(indices,ptr,row,column):
    lo=ptr[row];hi=ptr[row+1]
    while lo<hi:
        middle=(lo+hi)//2
        if indices[middle]<column:lo=middle+1
        else:hi=middle
    if lo>=ptr[row+1] or indices[lo]!=column:raise ValueError('Missing stiffness graph entry')
    return lo


@njit(cache=True)
def assemble(local,inv,volume,mu,lam,indices,ptr,blocks):
    grad=np.empty((4,3))
    for e in range(len(local)):
        for a in range(3):
            grad[0,a]=0.
            for i in range(3):grad[i+1,a]=inv[e,i,a];grad[0,a]-=inv[e,i,a]
        for i in range(4):
            row=local[e,i]
            if row<0:continue
            for j in range(4):
                column=local[e,j]
                if column<0:continue
                index=locate(indices,ptr,row,column);dot=0.
                for a in range(3):dot+=grad[i,a]*grad[j,a]
                for a in range(3):
                    for b in range(3):blocks[index,a,b]+=volume[e]*(lam*grad[i,a]*grad[j,b]+mu*grad[i,b]*grad[j,a]+(mu*dot if a==b else 0.))


def build(rest,tets,fixed,young=206000.,poisson=.45,density=1000.,dt=None):
    nodes=np.flatnonzero(~fixed);mapping=np.full(len(rest),-1,dtype=np.int32);mapping[nodes]=np.arange(len(nodes),dtype=np.int32)
    local=mapping[tets];flat=local.ravel();valid=flat>=0
    columns=np.repeat(np.arange(len(tets),dtype=np.int32),4)
    incidence=coo_matrix((np.ones(np.count_nonzero(valid),dtype=np.int32),(flat[valid],columns[valid])),shape=(len(nodes),len(tets))).tocsr()
    del columns,flat,valid
    graph=(incidence@incidence.T).tocsr();del incidence
    graph.sort_indices();indices=graph.indices.astype(np.int32,copy=True);ptr=graph.indptr.astype(np.int32,copy=True);del graph
    dm=np.stack([rest[tets[:,i]]-rest[tets[:,0]] for i in (1,2,3)],axis=2)
    volume=np.abs(np.linalg.det(dm))/6;inv=np.linalg.inv(dm);del dm
    if np.any(volume<=1e-18):raise ValueError('Invalid preconditioner elements')
    mu=young/(2*(1+poisson));lam=young*poisson/((1+poisson)*(1-2*poisson));blocks=np.zeros((len(indices),3,3))
    assemble(local,inv,volume,mu,lam,indices,ptr,blocks);del local,inv
    mass=np.zeros(len(rest))
    for i in range(4):np.add.at(mass,tets[:,i],density*volume/4)
    if dt is not None:
        for row in range(len(nodes)):
            index=locate(indices,ptr,row,row)
            for axis in range(3):blocks[index,axis,axis]+=mass[nodes[row]]/dt**2
    # Keep the 3x3 blocks. Expanding to scalar CSR duplicates the entries and
    # makes smoothed aggregation allocate a second full-sized matrix.
    return bsr_matrix((blocks,indices,ptr),shape=(3*len(nodes),3*len(nodes))),nodes,mass
