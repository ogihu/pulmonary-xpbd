"""Experimental dynamic auxiliary preconditioner, not a change to FEM forces.

Only the approximate inverse uses K_P1 + lumped M_P1 / dt**2. The actual
dynamic equation still uses the original consistent P2 mass and residual.
Construction is confined to the isolated probe worker.
"""
import numpy as np


def dynamic_reference(*args,dt=1/240,**kwargs):
    if not np.isfinite(dt) or dt<=0:raise ValueError('Positive finite dt is required')
    from . import p2_reference
    from .p2_chunked_state import dynamic_reference as construct
    import pyamg
    original=p2_reference.build
    original_amg=pyamg.smoothed_aggregation_solver
    def build(*args,**options):
        options['dt']=dt
        return original(*args,**options)
    def aggregation(*args,**options):
        # Diagonal relaxation avoids the expensive block Gauss-Seidel sweeps.
        # The complete hierarchy remains; this is not stand-alone Jacobi.
        options['presmoother']=('jacobi',{'omega':1.,'iterations':3})
        options['postsmoother']=('jacobi',{'omega':1.,'iterations':3})
        return original_amg(*args,**options)
    try:
        p2_reference.build=build
        pyamg.smoothed_aggregation_solver=aggregation
        return construct(*args,dt=dt,**kwargs)
    finally:
        p2_reference.build=original
        pyamg.smoothed_aggregation_solver=original_amg
