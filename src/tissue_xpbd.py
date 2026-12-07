"""Two stretch-DOF biaxial specimen, finite-strain XPBD.

This validates the material constraint, NOT a 3D anisotropic patient vessel.
Stress and energy are per reference volume. Generalized inertia rho*L^2.
"""
import json
from pathlib import Path
import numpy as np
from scipy.optimize import root
from numba import njit
from .tissue_material import energy,nominal_stress


@njit(cache=True)
def _state(q, parameters):
    x,y=q; c,k1,k2,theta=parameters
    cs=np.cos(theta)**2; sn=np.sin(theta)**2
    ef=max(x*x*cs+y*y*sn-1,0.)
    z=k2*ef*ef
    if z>80:raise ValueError('Constitutive exponent exceeds specimen domain')
    w=.5*c*(x*x+y*y+(x*y)**-2-3)+k1/k2*np.expm1(z)
    fiber=4*k1*ef*np.exp(z)
    px=c*(x-1/(x**3*y*y))+fiber*x*cs
    py=c*(y-1/(y**3*x*x))+fiber*y*sn
    return w,np.array([px,py])


@njit(cache=True)
def solve_stress(parameters, imposed_pa, max_steps=30000):
    q=np.ones(2); v=np.zeros(2); dt=.00002; mass=1000*.007**2
    inv=1/mass; alpha=1/dt**2; imposed_pa=np.asarray(imposed_pa)
    converged=False
    for step in range(max_steps):
        old=q.copy(); fraction=min(1.,(step+1)/100)
        q=q+.99*dt*v+dt*dt*inv*imposed_pa*fraction
        lag=0.
        for iteration in range(24):
            w,stress=_state(q,parameters)
            if w<1e-16:break
            c=np.sqrt(2*w); g=stress/c
            dl=(-c-alpha*lag)/(inv*(g@g)+alpha)
            delta=inv*g*dl
            # One factor for all DOFs AND the multiplier keeps the projection consistent.
            scale=min(1.,.02/max(np.linalg.norm(delta),1e-30))
            q+=delta*scale;lag+=dl*scale
        if not np.isfinite(q).all() or np.any(q<.5) or np.any(q>3):
            raise FloatingPointError('Biaxial XPBD exceeded specimen domain')
        v=(q-old)/dt
        _,stress=_state(q,parameters)
        relative=float(np.linalg.norm(stress-imposed_pa)/max(np.linalg.norm(imposed_pa),1))
        if step>100 and relative<1e-4 and np.linalg.norm(q-old)<1e-7:
            converged=True;break
    return q,relative,step+1,converged


def main():
    base=Path(__file__).resolve().parents[2]/'03_분석결과'/'09_verified_upgrade'
    fit=json.loads((base/'tissue_leave_one_animal_out.json').read_text(encoding='utf-8'))
    parameters=fit['folds'][0]['parameters_c_pa_k1_pa_k2_theta_rad']
    cases=[]
    for target in ([1.12,1.15],[1.2,1.3],[1.35,1.2]):
        stress=nominal_stress(np.array([target]),parameters)[0]
        q,r,n,converged=solve_stress(np.asarray(parameters),stress)
        newton=root(lambda x:nominal_stress(x[None,:],parameters)[0]-stress,np.array(target)*.99)
        cases.append({'reference_stretches':target,'xpbd_stretches':q.tolist(),
            'newton_reference_stretches':newton.x.tolist(),'newton_success':bool(newton.success),
            'relative_force_residual':r,'steps':n,'converged':converged,
            'relative_stretch_error':float(np.linalg.norm(q-newton.x)/np.linalg.norm(newton.x))})
    result={'scope':'two_generalized_stretch_DOF_specimen_not_3D_patient',
        'parameters_from':'first_leave_one_animal_out_fold',
        'held_out_tissue_prediction_errors_reported_separately':True,'cases':cases,
        'passed':bool(all(c['converged'] and c['newton_success'] and c['relative_stretch_error']<1e-3 for c in cases))}
    (base/'tissue_xpbd_material_verification.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
