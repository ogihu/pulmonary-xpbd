"""Low-memory block Jacobi experiment for the unchanged consistent-P2 equation."""
import numpy as np
from numba import njit
from scipy.sparse.linalg import LinearOperator


@njit(cache=True)
def diagonal_blocks(data,indices,indptr):
    result=np.empty((len(indptr)-1,3,3))
    for row in range(len(indptr)-1):
        found=False
        for index in range(indptr[row],indptr[row+1]):
            if indices[index]==row:
                result[row]=data[index];found=True;break
        if not found:raise ValueError('Missing auxiliary diagonal block')
    return result


class BlockJacobi:
    def __init__(self,matrix,**unused):
        if matrix.format!='bsr' or matrix.blocksize!=(3,3):
            raise ValueError('Expected native 3x3 auxiliary blocks')
        self.inverse=np.linalg.inv(diagonal_blocks(matrix.data,matrix.indices,matrix.indptr))
        if not np.isfinite(self.inverse).all():raise ValueError('Invalid block inverse')
        self.shape=matrix.shape
    def apply(self,value):
        return np.einsum('nij,nj->ni',self.inverse,np.asarray(value).reshape(-1,3)).ravel()
    def aspreconditioner(self):return LinearOperator(self.shape,matvec=self.apply,dtype=float)


def dynamic_reference(*args,**kwargs):
    import pyamg
    from .p2_inertial_preconditioner import dynamic_reference as construct
    original=pyamg.smoothed_aggregation_solver
    try:
        pyamg.smoothed_aggregation_solver=BlockJacobi
        return construct(*args,**kwargs)
    finally:pyamg.smoothed_aggregation_solver=original
