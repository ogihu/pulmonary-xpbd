"""Experimental FP64 recomputation of material state in bounded-size chunks.

Uses the existing element force/tangent kernels and identical quadrature. No
material, load, mass, Newton tolerance or residual normalization is changed.
"""
import numpy as np
from .p2_fem import QuadraticStVK, volume_operator, pressure_operator


class ChunkedQuadraticStVK(QuadraticStVK):
    def __init__(self,*args,chunk_elements=16384,**kwargs):
        defer=kwargs.pop('defer_runtime_buffers',False)
        self.chunk_elements=chunk_elements
        super().__init__(*args,defer_runtime_buffers=True,**kwargs)
        if not defer:self.allocate_runtime_buffers()

    def allocate_runtime_buffers(self):
        if self.runtime_buffers_ready:return
        size=min(self.chunk_elements,self._element_count)
        self.fs=np.zeros((size,len(self.weights),3,3));self.ss=np.zeros_like(self.fs)
        self.jac=np.ones((self._element_count,len(self.weights)))
        self.u=np.zeros_like(self.rest);self.g=self.u.copy();self.out=self.u.copy()
        self.external=self.u.copy();self.buffer=self.u.copy();self.runtime_buffers_ready=True

    def tangent_chunk_state(self,start,stop):
        if stop-start>len(self.fs):raise ValueError('GPU chunk exceeds CPU state buffer')
        count=stop-start
        volume_operator(self.cells[start:stop],self.gl[start:stop],self.volume[start:stop],
            self.derivatives,self.weights,self.u,self.mu,self.lam,self.fs[:count],self.ss[:count],
            self.buffer,self.jac[start:stop],self.u,False)
        return self.fs[:count],self.ss[:count]

    def evaluate(self,u,pressure):
        if not self.runtime_buffers_ready:raise RuntimeError('Runtime buffers were not allocated')
        self.u[:]=u;self.pressure=float(pressure);self.g[:]=0.;energy=0.
        for start in range(0,self._element_count,len(self.fs)):
            stop=min(start+len(self.fs),self._element_count);count=stop-start
            energy+=volume_operator(self.cells[start:stop],self.gl[start:stop],self.volume[start:stop],
                self.derivatives,self.weights,self.u,self.mu,self.lam,self.fs[:count],self.ss[:count],
                self.buffer,self.jac[start:stop],self.u,False)
            self.g+=self.buffer
        pressure_operator(self.rest+self.u,self.faces,self.face_n,self.face_derivatives,
            self.face_weights,self.pressure,self.external,self.u,False)
        self.g-=self.external;self.ready=True
        return energy,self.g,self.jac

    def tangent(self,direction):
        if not self.ready:raise RuntimeError('Evaluate before tangent')
        self.out[:]=0.
        for start in range(0,self._element_count,len(self.fs)):
            stop=min(start+len(self.fs),self._element_count);count=stop-start
            self.tangent_chunk_state(start,stop)
            volume_operator(self.cells[start:stop],self.gl[start:stop],self.volume[start:stop],
                self.derivatives,self.weights,self.u,self.mu,self.lam,self.fs[:count],self.ss[:count],
                self.buffer,self.jac[start:stop],direction,True)
            self.out+=self.buffer
        pressure_operator(self.rest+self.u,self.faces,self.face_n,self.face_derivatives,
            self.face_weights,self.pressure,self.buffer,direction,True)
        self.out-=self.buffer
        return self.out


def dynamic_reference(*args,**kwargs):
    # Isolated worker construction only. Restore the factory even on failure;
    # no baseline source file or published model is overwritten.
    from . import p2_reference
    from .p2_dynamic import QuadraticDynamic
    previous=p2_reference.QuadraticStVK
    try:
        p2_reference.QuadraticStVK=ChunkedQuadraticStVK
        return QuadraticDynamic(*args,**kwargs)
    finally:p2_reference.QuadraticStVK=previous
