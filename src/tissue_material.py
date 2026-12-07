"""Incompressible plane-stress HGO law for biaxial tissue validation.

Two symmetric fiber families, tension only. Parameters c,k1 in Pa;
k2 dimensionless, theta radians from the axial direction.
"""
import numpy as np


def energy(stretches, parameters):
    x,y=np.asarray(stretches).T
    c,k1,k2,theta=parameters
    invariant=x*x+y*y+(x*y)**-2
    ef=np.maximum(x*x*np.cos(theta)**2+y*y*np.sin(theta)**2-1,0)
    exponent=k2*ef*ef
    if np.any(exponent>80):raise ValueError('HGO exponent outside supported domain')
    return .5*c*(invariant-3)+k1/k2*np.expm1(exponent)


def nominal_stress(stretches, parameters):
    x,y=np.asarray(stretches).T
    c,k1,k2,theta=parameters
    cs=np.cos(theta)**2; sn=np.sin(theta)**2
    ef=np.maximum(x*x*cs+y*y*sn-1,0)
    exponent=k2*ef*ef
    if np.any(exponent>80):raise ValueError('HGO exponent outside supported domain')
    fiber=4*k1*ef*np.exp(exponent)
    return np.stack([c*(x-1/(x**3*y*y))+fiber*x*cs,
                     c*(y-1/(y**3*x*x))+fiber*y*sn],axis=-1)
