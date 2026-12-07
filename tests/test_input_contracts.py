"""Reject corrupted physical inputs instead of silently changing constraints/mass."""
import numpy as np
import pytest
from src.verified_linear import prepare


@pytest.mark.parametrize('problem', ['mask', 'index', 'fractional', 'young', 'density', 'poisson', 'orphan', 'nan'])
def test_invalid_physical_inputs_are_rejected(problem):
    rest=np.array([[0.,0.,0.],[1.,0.,0.],[0.,1.,0.],[0.,0.,1.]])
    tets=np.array([[0,1,2,3]])
    mask=np.zeros_like(rest,dtype=bool)
    e,nu,rho=206000.,.45,1000.
    if problem=='mask':mask=mask.astype(int)
    if problem=='index':tets[0,3]=-1
    if problem=='fractional':tets=tets.astype(float)+.1
    if problem=='young':e=-1
    if problem=='density':rho=0
    if problem=='poisson':nu=.5
    if problem=='orphan':
        rest=np.vstack([rest,[1.,1.,1.]])
        mask=np.zeros_like(rest,dtype=bool)
    if problem=='nan':rest[0,0]=np.nan
    with pytest.raises(ValueError):prepare(rest,tets,e,nu,rho,mask)
