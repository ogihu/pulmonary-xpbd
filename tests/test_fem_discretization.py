import numpy as np
from src.fast_fem_kernels import FastStVK
from src.fem_discretization import refine,preconditioner_matrix
from src.verified_linear import prepare,reduced_stiffness


def test_block_assembly_matches_independent_strain_matrix_assembly():
    rest=np.array([[0.,0,0],[.01,0,0],[0,.01,0],[0,0,.01]])
    tets=np.array([[0,1,2,3]]);fixed=np.array([True,True,False,False]);backend=FastStVK(rest,tets,np.empty((0,3),dtype=int))
    matrix,nodes,mass=preconditioner_matrix(backend,fixed,1000.,.01)
    system=prepare(rest,tets,206000.,.45,1000.,np.repeat(fixed[:,None],3,axis=1));k,free=reduced_stiffness(system)
    expected=k.toarray()+np.diag(1/system.inverse_mass[free]/.01**2)
    np.testing.assert_allclose(matrix.toarray(),expected,rtol=1e-12,atol=1e-12)


def test_uniform_refinement_preserves_volume_pressure_area_and_boundary():
    rest=np.array([[0.,0,0],[.01,0,0],[0,.01,0],[0,0,.01]]);tets=np.array([[0,1,2,3]]);faces=np.array([[1,2,3]]);fixed=np.array([True,True,True,False])
    points,cells,pressure,mask,edges=refine(rest,tets,faces,fixed)
    backend=FastStVK(points,cells,pressure)
    np.testing.assert_allclose(backend.vol.sum(),.01**3/6,rtol=1e-13)
    vector=np.cross(points[pressure[:,1]]-points[pressure[:,0]],points[pressure[:,2]]-points[pressure[:,0]]).sum(axis=0)
    np.testing.assert_allclose(vector,np.cross(rest[2]-rest[1],rest[3]-rest[1]),atol=1e-18)
    assert len(cells)==8 and len(pressure)==4 and mask.sum()==6


def test_refinement_does_not_create_increasingly_thin_elements():
    from src.tube_benchmark import tube
    p,t,_,f,_=tube(sectors=8,layers=4);fixed=np.isclose(np.abs(p[:,2]),.015)
    pairs=np.array([[0,1],[0,2],[0,3],[1,2],[1,3],[2,3]])
    initial=None
    for level in range(4):
        dm=np.stack([p[t[:,i]]-p[t[:,0]] for i in (1,2,3)],axis=2);edge=np.linalg.norm(p[t[:,pairs[:,0]]]-p[t[:,pairs[:,1]]],axis=2)
        quality=float((edge.max(axis=1)/np.abs(np.linalg.det(dm))**(1/3)).max())
        if initial is None:initial=quality
        assert quality<=initial*1.05
        p,t,f,fixed,_=refine(p,t,f,fixed)
