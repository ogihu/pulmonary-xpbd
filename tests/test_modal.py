import numpy as np
from src.tube_benchmark import tube,pressure_force
from src.verified_linear import prepare,reference_solve
from src.modal_linear import prepare_modes,step


def test_full_modal_step_is_same_FEM_without_truncation():
    p,t,fixed,faces,outer=tube()
    system=prepare(p,t,206000,.45,1000,fixed)
    force=pressure_force(p,faces,133.322368)
    values,shapes,f=prepare_modes(system,force)
    assert len(values)==system.free.sum()
    q=np.zeros(len(values));v=q.copy();u=np.zeros_like(p);uv=u.copy()
    for pressure in (10.,20.,35.,60.):
        predictor=u+.95*.0001*uv
        expected=reference_solve(system,force*pressure,dt=.0001,predictor=predictor)
        q,v=step(q,v,pressure,values,f,.0001,.95)
        actual=(shapes@q).reshape(-1,3)
        assert np.linalg.norm(actual-expected)/np.linalg.norm(expected)<1e-10
        uv=(actual-u)/.0001;u=actual
