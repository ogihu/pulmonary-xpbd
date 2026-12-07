"""Full modal basis for small linear FEM. No modes are discarded.

Mass-normalized modes make each elastic constraint independent: C_i=sqrt(k_i)q_i.
One scalar XPBD projection is exact for each mode at an implicit Euler step.
"""
import numpy as np
from scipy.linalg import eigh
from .verified_linear import stiffness


def prepare_modes(system, force_per_unit):
    free=system.free
    k=stiffness(system)[free][:,free].toarray()
    masses=1/system.inverse_mass[free]
    values,vectors=eigh(k,np.diag(masses))
    if np.any(values<=0):raise ValueError('Modal reference has an unconstrained mechanism')
    shapes=np.zeros((system.rest.size,len(values)));shapes[free]=vectors
    return values,shapes,shapes.T@np.asarray(force_per_unit).ravel()


def step(q,v,pressure,values,force,dt,retention):
    predicted=q+retention*dt*v+dt*dt*force*pressure
    updated=predicted/(1+dt*dt*values)
    return updated,(updated-q)/dt
