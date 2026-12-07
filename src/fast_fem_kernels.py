"""Fused FP64 StVK/follower kernels. No altered material, load, or damping."""
import numpy as np
from numba import njit


@njit(cache=True)
def gradient_kernel(tets,inv,vol,faces,rest,u,mu,lam,pressure,fstate,sstate,output,jac):
    output[:]=0.;energy=0.;f=np.empty((3,3));strain=np.empty((3,3));s=np.empty((3,3));p=np.empty((3,3))
    for e in range(len(tets)):
        for a in range(3):
            for b in range(3):
                v=1. if a==b else 0.
                for k in range(3):v+=(u[tets[e,k+1],a]-u[tets[e,0],a])*inv[e,k,b]
                f[a,b]=v;fstate[e,a,b]=v
        trace=0.;squared=0.
        for a in range(3):
            for b in range(3):
                v=-(1. if a==b else 0.)
                for k in range(3):v+=f[k,a]*f[k,b]
                strain[a,b]=v*.5;squared+=v*v*.25
            trace+=strain[a,a]
        energy+=vol[e]*(mu*squared+.5*lam*trace*trace)
        for a in range(3):
            for b in range(3):s[a,b]=2*mu*strain[a,b]+(lam*trace if a==b else 0.);sstate[e,a,b]=s[a,b]
        for a in range(3):
            for b in range(3):
                v=0.
                for k in range(3):v+=f[a,k]*s[k,b]
                p[a,b]=v
        for k in range(3):
            for a in range(3):
                value=0.
                for b in range(3):value+=vol[e]*p[a,b]*inv[e,k,b]
                output[tets[e,k+1],a]+=value;output[tets[e,0],a]-=value
        jac[e]=f[0,0]*(f[1,1]*f[2,2]-f[1,2]*f[2,1])-f[0,1]*(f[1,0]*f[2,2]-f[1,2]*f[2,0])+f[0,2]*(f[1,0]*f[2,1]-f[1,1]*f[2,0])
    if pressure!=0:
        for face in faces:
            a,b,c=face;ax=rest[b,0]+u[b,0]-rest[a,0]-u[a,0];ay=rest[b,1]+u[b,1]-rest[a,1]-u[a,1];az=rest[b,2]+u[b,2]-rest[a,2]-u[a,2]
            bx=rest[c,0]+u[c,0]-rest[a,0]-u[a,0];by=rest[c,1]+u[c,1]-rest[a,1]-u[a,1];bz=rest[c,2]+u[c,2]-rest[a,2]-u[a,2]
            for node in face:
                output[node,0]+=pressure/6*(ay*bz-az*by);output[node,1]+=pressure/6*(az*bx-ax*bz);output[node,2]+=pressure/6*(ax*by-ay*bx)
    return energy


@njit(cache=True)
def tangent_kernel(tets,inv,vol,faces,rest,u,mu,lam,pressure,fstate,sstate,direction,output):
    output[:]=0.;df=np.empty((3,3));de=np.empty((3,3));ds=np.empty((3,3));dp=np.empty((3,3))
    for e in range(len(tets)):
        for a in range(3):
            for b in range(3):
                value=0.
                for k in range(3):value+=(direction[tets[e,k+1],a]-direction[tets[e,0],a])*inv[e,k,b]
                df[a,b]=value
        trace=0.
        for a in range(3):
            for b in range(3):
                value=0.
                for k in range(3):value+=df[k,a]*fstate[e,k,b]+fstate[e,k,a]*df[k,b]
                de[a,b]=.5*value
            trace+=de[a,a]
        for a in range(3):
            for b in range(3):ds[a,b]=2*mu*de[a,b]+(lam*trace if a==b else 0.)
        for a in range(3):
            for b in range(3):
                value=0.
                for k in range(3):value+=df[a,k]*sstate[e,k,b]+fstate[e,a,k]*ds[k,b]
                dp[a,b]=value
        for k in range(3):
            for a in range(3):
                value=0.
                for b in range(3):value+=vol[e]*dp[a,b]*inv[e,k,b]
                output[tets[e,k+1],a]+=value;output[tets[e,0],a]-=value
    if pressure!=0:
        for face in faces:
            a,b,c=face
            for axis in range(3):
                j=(axis+1)%3;k=(axis+2)%3
                ej=rest[b,j]+u[b,j]-rest[a,j]-u[a,j];ek=rest[b,k]+u[b,k]-rest[a,k]-u[a,k]
                fj=rest[c,j]+u[c,j]-rest[a,j]-u[a,j];fk=rest[c,k]+u[c,k]-rest[a,k]-u[a,k]
                dj=direction[b,j]-direction[a,j];dk=direction[b,k]-direction[a,k]
                gj=direction[c,j]-direction[a,j];gk=direction[c,k]-direction[a,k]
                value=pressure/6*(dj*fk-dk*fj+ej*gk-ek*gj)
                for node in face:output[node,axis]+=value


class FastStVK:
    def __init__(self,rest,tets,faces,young=206000.,poisson=.45):
        self.rest=np.ascontiguousarray(rest,dtype=float);self.tets=np.ascontiguousarray(tets,dtype=np.int64);self.faces=np.ascontiguousarray(faces,dtype=np.int64)
        dm=np.stack([self.rest[self.tets[:,i]]-self.rest[self.tets[:,0]] for i in (1,2,3)],axis=2)
        self.inv=np.linalg.inv(dm);self.vol=np.abs(np.linalg.det(dm))/6
        if not np.isfinite(self.inv).all() or np.any(self.vol<=1e-18):raise ValueError('Invalid rest elements')
        self.mu=young/(2*(1+poisson));self.lam=young*poisson/((1+poisson)*(1-2*poisson))
        self.u=np.zeros_like(self.rest);self.f=np.empty_like(self.inv);self.s=np.empty_like(self.inv);self.g=np.zeros_like(self.rest);self.j=np.ones(len(tets));self.out=np.zeros_like(self.rest)
        self.mass=np.zeros(len(rest))
        self.pressure=0.;self.ready=False
    def evaluate(self,u,pressure):
        self.u[:]=np.asarray(u).reshape(self.rest.shape);self.pressure=float(pressure)
        energy=gradient_kernel(self.tets,self.inv,self.vol,self.faces,self.rest,self.u,self.mu,self.lam,self.pressure,self.f,self.s,self.g,self.j)
        self.ready=True
        return energy,self.g,self.j
    def tangent(self,direction):
        if not self.ready:raise RuntimeError('Evaluate current state before tangent')
        tangent_kernel(self.tets,self.inv,self.vol,self.faces,self.rest,self.u,self.mu,self.lam,self.pressure,self.f,self.s,np.asarray(direction).reshape(self.rest.shape),self.out)
        return self.out
