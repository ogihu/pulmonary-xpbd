import numpy as np
from src.low_memory_preconditioner import build
from src.fast_fem_kernels import FastStVK
from src.fem_discretization import preconditioner_matrix,refine
from src.p2_fem import QuadraticStVK
from src.p2_reference import QuadraticReference,prolong
from tests.test_verified_linear import cube


def test_low_memory_assembly_is_the_same_matrix():
    p,t,fixed=cube();mask=fixed.all(axis=1);f=np.empty((0,3),dtype=int)
    expected,nodes,mass=preconditioner_matrix(FastStVK(p,t,f),mask,1000.,1/240)
    actual,selected,physical=build(p,t,mask,dt=1/240)
    np.testing.assert_array_equal(nodes,selected);np.testing.assert_allclose(mass,physical,rtol=1e-13)
    np.testing.assert_allclose(actual.toarray(),expected.toarray(),rtol=1e-12,atol=1e-10)


def test_nested_quadratic_prolongation_reproduces_a_quadratic_field():
    p,t,fixed=cube();f=np.empty((0,3),dtype=int);mask=fixed.all(axis=1)
    coarse=QuadraticStVK(p,t,f,mask);rest,tets,faces,bc,_=refine(p,t,f,mask);fine=QuadraticStVK(rest,tets,faces,bc)
    def field(x):return np.c_[x[:,0]**2+2*x[:,1]*x[:,2],x[:,1]**2,x[:,0]*x[:,2]]
    np.testing.assert_allclose(prolong(coarse,field(coarse.rest),fine),field(fine.rest),atol=1e-17)


def test_block_storage_matches_point_aggregation_on_the_same_residual():
    import pyamg
    from src.balanced_tube_mesh import mesh
    from src.fem_discretization import rigid_modes
    from src.p2_dynamic import QuadraticDynamic
    from src.patient_reduced import pressure_protocol
    from src.vtk_loader import MMHG_TO_PA
    args=mesh(4,2,12)
    block=QuadraticDynamic(*args)
    matrix,nodes,_=build(block.backend.rest,block.backend.linear_cells,block.backend.fixed)
    assert matrix.format=='bsr' and len(nodes)>=5000
    direction=np.random.default_rng(7).normal(size=matrix.shape[0])
    np.testing.assert_allclose(matrix@direction,matrix.tocsr()@direction,rtol=1e-12,atol=0)
    point=QuadraticDynamic(*args)
    point.pre=pyamg.smoothed_aggregation_solver(matrix.tocsr(),B=rigid_modes(block.backend.rest[nodes]),
        max_coarse=100,symmetry='symmetric').aspreconditioner()
    pressure=10*MMHG_TO_PA*pressure_protocol(25/240,'filtered_release')
    block_metrics=block.advance(pressure);point_metrics=point.advance(pressure)
    assert block_metrics['relative_force_residual']<=1e-7 and point_metrics['relative_force_residual']<=1e-7
    assert block_metrics['minimum_quadrature_jacobian']>0 and point_metrics['minimum_quadrature_jacobian']>0
    scale=max(float(np.linalg.norm(point.u)),1e-30)
    assert float(np.linalg.norm(block.u-point.u))/scale<1e-6


def test_quadratic_static_reference_reaches_full_force_equilibrium():
    p,t,fixed=cube();mask=fixed.all(axis=1);faces=np.array([[1,2,6],[1,6,5]])
    reference=QuadraticReference(p,t,faces,mask)
    u,result=reference.solve(1000.)
    assert result['relative_force_residual']<1e-7 and result['minimum_quadrature_jacobian']>0
    assert np.max(np.abs(u[reference.backend.fixed]))==0
