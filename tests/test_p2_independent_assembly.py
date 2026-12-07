import numpy as np
from scipy.spatial import cKDTree
from skfem import MeshTet,Basis,FacetBasis,ElementTetP2,ElementVector,asm,LinearForm
from skfem.models.elasticity import linear_elasticity,lame_parameters
from skfem.helpers import dot
from src.p2_fem import QuadraticStVK
from src.vtk_loader import _oriented_boundary_faces
from tests.test_p2_fem import geometry


def test_quadratic_stiffness_and_pressure_match_independent_scikit_fem():
    p,t,_=geometry();faces=_oriented_boundary_faces(p,t)
    backend=QuadraticStVK(p,t,faces,np.zeros(len(p),dtype=bool));backend.evaluate(np.zeros_like(backend.rest),0.)
    columns=[]
    for j in range(backend.rest.size):
        v=np.zeros_like(backend.rest);v.ravel()[j]=1.;columns.append(backend.tangent(v).ravel().copy())
    actual=np.column_stack(columns)
    mesh=MeshTet(p.T,t.T);basis=Basis(mesh,ElementVector(ElementTetP2()),intorder=4)
    distance,nodes=cKDTree(backend.rest).query(basis.doflocs[:,::3].T)
    assert distance.max()<1e-15
    permutation=np.argsort((nodes[:,None]*3+np.arange(3)).ravel())
    expected=asm(linear_elasticity(*lame_parameters(206000.,.45)),basis).toarray()[permutation][:,permutation]
    np.testing.assert_allclose(actual,expected,rtol=2e-12,atol=2e-10)
    @LinearForm
    def pressure(v,w):return -1100.*dot(v,w.n)
    load=asm(pressure,FacetBasis(mesh,ElementVector(ElementTetP2()),intorder=5))[permutation]
    backend.evaluate(np.zeros_like(backend.rest),1100.)
    np.testing.assert_allclose(backend.external.ravel(),load,rtol=2e-12,atol=1e-13)
