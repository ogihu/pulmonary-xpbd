"""Matrix-free FP64 quadratic StVK/follower operator. No primary-model overwrite."""
import numpy as np
from numba import njit
from .p2_elements import tetra_rule,triangle_rule,shape,quadratic_mesh


@njit(cache=True)
def volume_operator(cells,gl,volume,derivatives,weights,u,mu,lam,fs,ss,g,jac,direction,differentiate):
    g[:]=0.;energy=0.;grad=np.empty((10,3));f=np.empty((3,3));strain=np.empty((3,3));s=np.empty((3,3));p=np.empty((3,3))
    df=np.empty((3,3));de=np.empty((3,3));ds=np.empty((3,3));dp=np.empty((3,3))
    for e in range(len(cells)):
        for q in range(len(weights)):
            for n in range(10):
                for b in range(3):
                    value=0.
                    for k in range(4):value+=derivatives[q,n,k]*gl[e,k,b]
                    grad[n,b]=value
            if not differentiate:
                for a in range(3):
                    for b in range(3):
                        value=1. if a==b else 0.
                        for n in range(10):value+=u[cells[e,n],a]*grad[n,b]
                        f[a,b]=value;fs[e,q,a,b]=value
                trace=0.;squared=0.
                for a in range(3):
                    for b in range(3):
                        value=-(1. if a==b else 0.)
                        for k in range(3):value+=f[k,a]*f[k,b]
                        strain[a,b]=.5*value;squared+=.25*value*value
                    trace+=strain[a,a]
                energy+=volume[e]*weights[q]*(mu*squared+.5*lam*trace*trace)
                for a in range(3):
                    for b in range(3):s[a,b]=2*mu*strain[a,b]+(lam*trace if a==b else 0.);ss[e,q,a,b]=s[a,b]
                for a in range(3):
                    for b in range(3):
                        value=0.
                        for k in range(3):value+=f[a,k]*s[k,b]
                        p[a,b]=value
                jac[e,q]=f[0,0]*(f[1,1]*f[2,2]-f[1,2]*f[2,1])-f[0,1]*(f[1,0]*f[2,2]-f[1,2]*f[2,0])+f[0,2]*(f[1,0]*f[2,1]-f[1,1]*f[2,0])
            else:
                for a in range(3):
                    for b in range(3):
                        value=0.
                        for n in range(10):value+=direction[cells[e,n],a]*grad[n,b]
                        df[a,b]=value
                trace=0.
                for a in range(3):
                    for b in range(3):
                        value=0.
                        for k in range(3):value+=df[k,a]*fs[e,q,k,b]+fs[e,q,k,a]*df[k,b]
                        de[a,b]=.5*value
                    trace+=de[a,a]
                for a in range(3):
                    for b in range(3):ds[a,b]=2*mu*de[a,b]+(lam*trace if a==b else 0.)
                for a in range(3):
                    for b in range(3):
                        value=0.
                        for k in range(3):value+=df[a,k]*ss[e,q,k,b]+fs[e,q,a,k]*ds[k,b]
                        dp[a,b]=value
                p[:]=dp
            for n in range(10):
                for a in range(3):
                    value=0.
                    for b in range(3):value+=p[a,b]*grad[n,b]
                    g[cells[e,n],a]+=volume[e]*weights[q]*value
    return energy


@njit(cache=True)
def pressure_operator(points,faces,nvalues,derivatives,weights,pressure,out,direction,differentiate):
    out[:]=0.;tr=np.empty(3);ts=np.empty(3);dr=np.empty(3);ds=np.empty(3)
    for face in faces:
        for q in range(len(weights)):
            for a in range(3):
                tr[a]=ts[a]=dr[a]=ds[a]=0.
                for n in range(6):
                    tr[a]+=points[face[n],a]*derivatives[q,n,0];ts[a]+=points[face[n],a]*derivatives[q,n,1]
                    if differentiate:dr[a]+=direction[face[n],a]*derivatives[q,n,0];ds[a]+=direction[face[n],a]*derivatives[q,n,1]
            for a in range(3):
                b=(a+1)%3;c=(a+2)%3
                normal=dr[b]*ts[c]-dr[c]*ts[b]+tr[b]*ds[c]-tr[c]*ds[b] if differentiate else tr[b]*ts[c]-tr[c]*ts[b]
                for n in range(6):out[face[n],a]-=pressure*weights[q]*nvalues[q,n]*normal


@njit(cache=True)
def consistent_mass(cells,volume,nvalues,weights,density,value,out):
    out[:]=0.;interpolated=np.empty(3)
    for e in range(len(cells)):
        for q in range(len(weights)):
            for a in range(3):
                interpolated[a]=0.
                for n in range(10):interpolated[a]+=nvalues[q,n]*value[cells[e,n],a]
            for n in range(10):
                for a in range(3):out[cells[e,n],a]+=density*volume[e]*weights[q]*nvalues[q,n]*interpolated[a]


class QuadraticStVK:
    def __init__(self,rest,tets,faces,fixed,young=206000.,poisson=.45,defer_runtime_buffers=False):
        self.rest,self.cells,self.faces,self.fixed,self.linear_cells,self.linear_faces=quadratic_mesh(rest,tets,faces,fixed)
        self.corners=np.asarray(tets);self.original_rest=np.asarray(rest)
        dm=np.stack([rest[tets[:,i]]-rest[tets[:,0]] for i in (1,2,3)],axis=2);inv=np.linalg.inv(dm)
        self.volume=np.abs(np.linalg.det(dm))/6;self.gl=np.concatenate((-inv.sum(axis=1)[:,None,:],inv),axis=1)
        self.bary,self.weights=tetra_rule();self.n,self.derivatives=shape(self.bary)
        b,w=triangle_rule();self.face_n,dl=shape(b);self.face_derivatives=dl@np.array([[-1.,-1],[1,0],[0,1]])
        self.face_weights=w;self.mu=young/(2*(1+poisson));self.lam=young*poisson/((1+poisson)*(1-2*poisson))
        self._element_count=len(tets);self.pressure=0.;self.ready=False;self.runtime_buffers_ready=False
        if not defer_runtime_buffers:self.allocate_runtime_buffers()
    def allocate_runtime_buffers(self):
        if self.runtime_buffers_ready:return
        self.fs=np.zeros((self._element_count,len(self.weights),3,3));self.ss=np.zeros_like(self.fs)
        self.jac=np.ones((self._element_count,len(self.weights)))
        self.u=np.zeros_like(self.rest);self.g=self.u.copy();self.out=self.u.copy();self.external=self.u.copy();self.buffer=self.u.copy()
        self.runtime_buffers_ready=True
    def evaluate(self,u,pressure):
        if not self.runtime_buffers_ready:raise RuntimeError('Runtime buffers were not allocated')
        self.u[:]=u;self.pressure=float(pressure)
        energy=volume_operator(self.cells,self.gl,self.volume,self.derivatives,self.weights,self.u,self.mu,self.lam,self.fs,self.ss,self.g,self.jac,self.u,False)
        pressure_operator(self.rest+self.u,self.faces,self.face_n,self.face_derivatives,self.face_weights,self.pressure,self.external,self.u,False)
        self.g-=self.external;self.ready=True
        return energy,self.g,self.jac
    def tangent(self,direction):
        if not self.runtime_buffers_ready:raise RuntimeError('Runtime buffers were not allocated')
        if not self.ready:raise RuntimeError('Evaluate before tangent')
        volume_operator(self.cells,self.gl,self.volume,self.derivatives,self.weights,self.u,self.mu,self.lam,self.fs,self.ss,self.out,self.jac,direction,True)
        pressure_operator(self.rest+self.u,self.faces,self.face_n,self.face_derivatives,self.face_weights,self.pressure,self.buffer,direction,True)
        self.out-=self.buffer;return self.out
    def mass_action(self,value,density=1000.):
        out=np.zeros_like(value);consistent_mass(self.cells,self.volume,self.n,self.weights,density,value,out);return out
