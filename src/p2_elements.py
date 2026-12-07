"""Straight-sided quadratic tetrahedra; same domain/material as P1.

Positive degree-four Keast rule, normalized weights sum to one:
https://people.sc.fsu.edu/~jburkardt/datasets/quadrature_rules_tet/keast5_x.txt
https://people.sc.fsu.edu/~jburkardt/datasets/quadrature_rules_tet/keast5_w.txt
No negative row-sum mass lumping: P2 uses its consistent mass operator.
"""
from itertools import permutations
import numpy as np
from .fem_discretization import refine

PAIRS=np.array([[0,1],[0,2],[0,3],[1,2],[1,3],[2,3]])


def tetra_rule():
    points=[];weights=[]
    for values,weight in (((.5,.5,0.,0.),.0190476190476190),
        ((.6984197043243866,.1005267652252045,.1005267652252045,.1005267652252045),.0885898247429807),
        ((.0568813795204234,.3143728734931922,.3143728734931922,.3143728734931922),.1328387466855907)):
        unique=sorted(set(permutations(values)));points.extend(unique);weights.extend([weight]*len(unique))
    return np.asarray(points),np.asarray(weights)


def shape(bary):
    bary=np.asarray(bary);n=bary.shape[-1];pairs=PAIRS if n==4 else np.array([[0,1],[0,2],[1,2]])
    values=np.concatenate((bary*(2*bary-1),4*bary[...,pairs[:,0]]*bary[...,pairs[:,1]]),axis=-1)
    derivatives=np.zeros((*bary.shape[:-1],n+len(pairs),n))
    for i in range(n):derivatives[...,i,i]=4*bary[...,i]-1
    for k,(a,b) in enumerate(pairs):derivatives[...,n+k,a]=4*bary[...,b];derivatives[...,n+k,b]=4*bary[...,a]
    return values,derivatives


def triangle_rule():
    bary=[(1/3,1/3,1/3)];weights=[.225]
    for a,b,w in ((.059715871789770,.470142064105115,.132394152788506),(.797426985353087,.101286507323456,.125939180544827)):
        values=sorted(set(permutations((a,b,b))));bary.extend(values);weights.extend([w]*3)
    return np.array(bary),np.array(weights)*.5


def quadratic_mesh(rest,tets,faces,fixed):
    points,linear_cells,linear_faces,mask,edges=refine(rest,tets,faces,fixed)
    keys=edges[:,0]*len(rest)+edges[:,1]
    raw=np.sort(tets[:,PAIRS],axis=-1);mid=np.searchsorted(keys,raw[...,0]*len(rest)+raw[...,1])+len(rest)
    cells=np.c_[tets,mid]
    pairs=np.array([[0,1],[0,2],[1,2]])
    raw=np.sort(faces[:,pairs],axis=-1);mid=np.searchsorted(keys,raw[...,0]*len(rest)+raw[...,1])+len(rest)
    pressure=np.c_[faces,mid]
    return points,cells,pressure,mask,linear_cells,linear_faces
