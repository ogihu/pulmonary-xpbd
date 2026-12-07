import numpy as np
from src.tissue_material import energy,nominal_stress


def test_nominal_stress_is_energy_gradient():
    # Test the smooth tensile branch; the zero-tension boundary is checked separately.
    x=np.array([[1.12,1.23],[1.38,1.20]])
    params=[2000,1000,.7,.6]; h=1e-6
    numeric=np.zeros_like(x)
    for j in range(2):
        dx=np.zeros_like(x);dx[:,j]=h
        numeric[:,j]=(energy(x+dx,params)-energy(x-dx,params))/(2*h)
    assert np.allclose(nominal_stress(x,params),numeric,atol=1e-4,rtol=1e-5)


def test_zero_stress_at_load_free_reference():
    assert np.max(np.abs(nominal_stress(np.ones((3,2)),[2000,1000,.7,.6])))==0
