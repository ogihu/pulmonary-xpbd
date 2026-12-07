import numpy as np
from src.verified_linear import prepare, reference_solve, implicit_step, residual, stiffness


def cube():
    p = np.array([[0,0,0],[1,0,0],[1,1,0],[0,1,0],
                  [0,0,1],[1,0,1],[1,1,1],[0,1,1]], dtype=float)*.01
    t = np.array([[0,1,2,6],[0,2,3,6],[0,3,7,6],
                  [0,7,4,6],[0,4,5,6],[0,5,1,6]])
    fixed = np.repeat((p[:,0] == 0)[:, None], 3, axis=1)
    return p, t, fixed


def test_energy_and_rigid_translation():
    p,t,fixed = cube()
    s = prepare(p,t,206000,.45,1000,fixed)
    u = np.tile([.001,.003,-.002],(8,1)).ravel()
    values = np.einsum('nci,ni->nc',s.rows,u[s.dofs])
    assert np.max(np.abs(values)) < 1e-14
    # Affine uniaxial extension: exact constitutive energy integral.
    u = p.copy()*0
    u[:,0] = .01*p[:,0]
    energy = .5*np.sum(np.einsum('nci,ni->nc',s.rows,u.ravel()[s.dofs])**2)
    mu=206000/(2*1.45); lam=206000*.45/(1.45*.1)
    assert np.isclose(energy,(mu+.5*lam)*.01**2*1e-6)


def test_static_reference_E_and_load_scaling():
    p,t,fixed=cube()
    f=np.zeros_like(p); f[p[:,0]>.009,0]=.01
    s=prepare(p,t,206000,.45,1000,fixed)
    u=reference_solve(s,f)
    assert residual(s,u,f) < 1e-10
    assert np.allclose(reference_solve(s,2*f),2*u,atol=1e-13)
    s2=prepare(p,t,412000,.45,1000,fixed)
    assert np.allclose(reference_solve(s2,f),u/2,atol=1e-13)


def test_xpbd_matches_implicit_FEM_with_identical_discretization():
    p,t,fixed=cube()
    s=prepare(p,t,206000,.45,1000,fixed)
    f=np.zeros_like(p); f[p[:,0]>.009,0]=.01
    dt=.0001
    expected=reference_solve(s,f,dt=dt)
    u,v=implicit_step(s,np.zeros_like(p),np.zeros_like(p),f,dt,iterations=300)
    assert np.linalg.norm(u-expected)/np.linalg.norm(expected) < 1e-7
    assert np.max(np.abs(u[fixed])) == 0


def test_projected_axis_constraint():
    p,t,fixed=cube(); fixed[:,2]=True
    s=prepare(p,t,206000,.45,1000,fixed)
    f=np.zeros_like(p); f[p[:,0]>.009]=[.01,.005,.02]
    expected=reference_solve(s,f,dt=.0001)
    u,_=implicit_step(s,np.zeros_like(p),np.zeros_like(p),f,.0001,iterations=300)
    assert np.max(np.abs(u[:,2])) == 0
    assert np.linalg.norm(u-expected)/np.linalg.norm(expected) < 1e-7


def test_static_relaxation_reaches_force_equilibrium():
    p,t,fixed=cube()
    s=prepare(p,t,206000,.45,1000,fixed)
    f=np.zeros_like(p); f[p[:,0]>.009,0]=.01
    expected=reference_solve(s,f)
    u=np.zeros_like(p); v=u.copy()
    for i in range(1500):
        u,v=implicit_step(s,u,v,f,.0001,40,.95)
        if residual(s,u,f)<1e-5: break
    assert residual(s,u,f)<1e-4
    assert np.linalg.norm(u-expected)/np.linalg.norm(expected)<1e-4
