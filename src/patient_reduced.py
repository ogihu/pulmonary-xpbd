"""Pressure-input rational Krylov reduction with matched full 3D FEM checks.

Reduced modal coordinates use scalar energy XPBD constraints. A truncated basis
is explicitly approximate; no claim of a new reduction/XPBD algorithm is made.
"""
from dataclasses import replace
from time import perf_counter
import numpy as np
from scipy.sparse import diags
from scipy.sparse.linalg import splu
from scipy.linalg import eigh
from .verified_linear import reduced_stiffness
from .patient_problem import PATIENT_BASELINE


def recipe_digest():
    from pathlib import Path
    import hashlib
    source=Path(__file__).resolve().parent;digest=hashlib.sha256()
    for name in ('patient_reduced.py','patient_problem.py','verified_linear.py','vtk_loader.py','upgrade_patient_3d.py'):
        digest.update(name.encode());digest.update((source/name).read_bytes())
    return digest.hexdigest()

PROBLEM_3D=replace(PATIENT_BASELINE,boundary_mode='end_xyz_fixed',dt_seconds=1/240)
DAMPING_RATE=5.0  # numerical engineering setting [1/s], not measured tissue damping


def retention(dt,rate=DAMPING_RATE):
    if not np.isfinite([dt,rate]).all() or dt<=0 or rate<0:raise ValueError('Invalid time integration')
    return np.exp(-rate*dt)


def prepare_reduction(system,force,rank=24,dt=PROBLEM_3D.dt_seconds):
    started=perf_counter();k,free=reduced_stiffness(system)
    mass=1/system.inverse_mass[free];f=np.asarray(force).ravel()[free]
    # One factorization serves basis construction and the full implicit FEM.
    dynamic=(k+diags(mass/dt**2)).tocsc();factor=splu(dynamic)
    vector=factor.solve(f);columns=[]
    # Reorthogonalized, mass-normalized rational Arnoldi. No waveform fitting.
    for _ in range(min(rank,len(free))):
        for repeat in range(2):
            for q in columns:vector-=q*np.dot(q*mass,vector)
        norm=np.sqrt(np.dot(vector*mass,vector))
        if norm<1e-20:break
        q=vector/norm;columns.append(q.copy());vector=factor.solve(mass*q)
    basis=np.column_stack(columns);kr=basis.T@(k@basis)
    values,rotation=eigh((kr+kr.T)*.5)
    if values.min()<=0:raise ValueError('Non-positive reduced stiffness')
    shapes=basis@rotation;mf=shapes.T@f
    return {'k':k,'mass':mass,'force':f,'free':free,'factor':factor,'shapes':shapes,
            'values':values,'modal_force':mf,'dt':dt,'preparation_seconds':perf_counter()-started}


def modal_step(q,v,pressure_scale,model,dt=None):
    dt=model['dt'] if dt is None else dt
    new=(q+retention(dt)*dt*v+dt**2*model['modal_force']*pressure_scale)/(1+dt**2*model['values'])
    return new,(new-q)/dt


def pressure_protocol(t,kind):
    if kind=='smooth':return .5*(1-np.cos(2*np.pi*.7*t))
    if kind=='release':return 1.0 if .1<=t<.55 else 0.0
    if kind=='filtered_release':
        if t<.1:return 0.
        if t<.3:return (t-.1)/.2
        if t<.55:return 1.
        return max(1-(t-.55)/.2,0.)
    if kind=='ramp':return min(t/.2,1.)
    raise ValueError('Unknown protocol')


def verify_transient(model,kind='release',seconds=1.):
    dt=model['dt'];n=len(model['free']);r=len(model['values'])
    u=np.zeros(n);v=u.copy();q=np.zeros(r);mv=q.copy()
    error2=0.;reference2=0.;max_abs=0.;max_ref=0.;full_time=0.;reduced_time=0.
    samples=[]
    for step in range(1,round(seconds/dt)+1):
        scale=pressure_protocol(step*dt,kind)
        started=perf_counter();old=u
        u=model['factor'].solve(model['mass']/dt**2*(u+retention(dt)*dt*v)+model['force']*scale)
        v=(u-old)/dt;full_time+=perf_counter()-started
        started=perf_counter();q,mv=modal_step(q,mv,scale,model);pred=model['shapes']@q
        reduced_time+=perf_counter()-started
        err=np.linalg.norm(pred-u);ref=np.linalg.norm(u)
        error2+=err**2;reference2+=ref**2;max_abs=max(max_abs,err);max_ref=max(max_ref,ref)
        if step%max(1,round(.1/dt))==0:samples.append({'time':step*dt,'error_m':err,'reference_norm_m':ref})
    return {'protocol':kind,'seconds':seconds,'steps':step,
            'trajectory_relative_l2':float(np.sqrt(error2/max(reference2,1e-30))),
            'peak_error_over_peak_reference':float(max_abs/max(max_ref,1e-30)),
            'FEM_online_seconds':full_time,'reduced_online_and_reconstruction_seconds':reduced_time,
            'samples':samples,'same_time_step':True,'preparation_excluded':True}
