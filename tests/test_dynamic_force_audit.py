import numpy as np
import pytest
from src.fast_fem_solver import FullReference
from src.dynamic_force_audit import equilibrium


@pytest.mark.parametrize('pressure',[0.,1000.])
def test_dynamic_equilibrium_accepts_full_FEM_with_nonzero_initial_velocity(pressure):
    rest=np.array([[0.,0,0],[.01,0,0],[0,.01,0],[0,0,.01],[.01,.01,.01]])
    tets=np.array([[0,1,2,3],[1,2,3,4]]);faces=np.array([[1,2,4]])
    reference=FullReference(rest,tets,faces,np.array([True,True,True,True,False]),preconditioner='lu')
    previous=reference.displacement();velocity=np.zeros_like(rest)
    reference.v[:]=[.0001,-.0002,.0003];velocity.ravel()[reference.free]=reference.v
    reference.advance(pressure);u=reference.displacement()
    inertia=reference.mass[:,None]/reference.dt**2*(u-previous-np.exp(-reference.rate*reference.dt)*reference.dt*velocity)
    result=equilibrium(reference.backend,u,inertia,pressure,reference.free)
    assert result['relative_force_residual']<2e-6
    assert result['minimum_jacobian']>0
    assert result['load_plus_inertia_scale_N']>0
    reference.close()
