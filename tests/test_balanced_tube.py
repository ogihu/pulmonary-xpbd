import numpy as np
from src.balanced_tube_mesh import mesh,interpolate,comparison,comparison_rule
from src.p2_fem import QuadraticStVK
from src.p2_elements import shape,tetra_rule
from src.tube_benchmark import tube


def test_balanced_mesh_keeps_the_original_polyhedral_domain_and_clamps():
    old,old_tets,_,_,_=tube(sectors=8,layers=4)
    p,t,f,fixed=mesh(1,1,3)
    np.testing.assert_allclose(p,old,atol=1e-17);np.testing.assert_array_equal(t,old_tets)
    volume0=None;area0=None
    for parameters in ((1,1,3),(2,2,6),(4,2,12)):
        p,t,f,fixed=mesh(*parameters);dm=np.stack([p[t[:,i]]-p[t[:,0]] for i in (1,2,3)],axis=2)
        volume=np.abs(np.linalg.det(dm)).sum()/6
        area=np.linalg.norm(np.cross(p[f[:,1]]-p[f[:,0]],p[f[:,2]]-p[f[:,0]]),axis=1).sum()/2
        if volume0 is None:volume0=volume;area0=area
        np.testing.assert_allclose(volume,volume0,rtol=1e-13);np.testing.assert_allclose(area,area0,rtol=1e-13)
        assert np.array_equal(fixed,np.isclose(np.abs(p[:,2]),.015))


def test_locator_reproduces_arbitrary_piecewise_quadratic_values():
    p,t,f,bc=mesh(2,2,6);b=QuadraticStVK(p,t,f,bc);rng=np.random.default_rng(81)
    values=rng.normal(size=(2,len(b.rest),3));dm=np.stack([p[t[:,i]]-p[t[:,0]] for i in (1,2,3)],axis=2);inverse=np.linalg.inv(dm)
    ids=rng.integers(0,len(t),size=250);bary=rng.dirichlet(np.ones(4),size=len(ids));n,_=shape(bary)
    query=np.einsum('en,ena->ea',bary,p[t[ids]])
    expected=np.einsum('en,kena->eka',n,values[:,b.cells[ids]])
    actual=interpolate(query,p,t,inverse,b.cells,values,2,2,6)
    np.testing.assert_allclose(actual,expected,atol=1e-12)
    np.testing.assert_allclose(interpolate(b.rest,p,t,inverse,b.cells,values,2,2,6),values.transpose(1,0,2),atol=1e-12)


def test_non_nested_comparison_does_not_introduce_a_quadratic_field_error():
    p,t,f,bc=mesh(1,1,3);coarse=QuadraticStVK(p,t,f,bc)
    p,t,f,bc=mesh(2,2,6);fine=QuadraticStVK(p,t,f,bc)
    def field(x):return np.c_[x[:,0]**2+x[:,1]*x[:,2],x[:,1]**2,x[:,0]*x[:,2]][None,:,:]
    for rule in (tetra_rule(),comparison_rule()):
        assert comparison(coarse,field(coarse.rest),(1,1,3),fine,field(fine.rest),rule).max()<1e-12
