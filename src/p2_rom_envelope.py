"""Post-validation analysis on the stored 240-Hz full-FEM cycle (read-only inputs).

Answers, with the same consistent-mass norm as the candidate gate:
  1. Linear (k, f0) versus nonlinear reduced dynamics, per reduced rank.
  2. Local error, maximum Green-Lagrange strain and minimum Jacobian.
  3. Whether the full-FEM response is quasi-static: inertial and damping forces
     against the applied pressure force, dynamic versus static fields, and
     loading/unloading differences at equal pressure.
The comparison covers the single stored cycle (10 mmHg, filtered_release).
The damping rate 5/s is the assumed numerical value of the reference problem.
"""
import argparse,hashlib,json,time
import numpy as np
from .p2_spatial_campaign import NEW
from .p2_fem import QuadraticStVK,pressure_operator
from .p2_dynamic import CachedConsistentMass
from .nonlinear_reduced import step
from .patient_reduced import pressure_protocol
from .vtk_loader import MMHG_TO_PA

DT,RATE,STEPS=1/240,5.,240
LINEAR_ZEROED=('cubic','quartic','f1','f2')


from .file_hash import sha256_file as sha


def truncated(model,rank,linear):
    """Galerkin tensors of the first `rank` mass-orthonormal vectors are leading sub-blocks."""
    out={k:v[(slice(0,rank),)*v.ndim].copy() for k,v in model.items()}
    if linear:
        for key in LINEAR_ZEROED:out[key][...]=0.
    return out


def simulate(model,rank):
    q=np.zeros(rank);v=q.copy();trace=np.zeros((STEPS,rank));started=time.perf_counter()
    for index in range(1,STEPS+1):
        q,v,_=step(q,v,pressure_protocol(index*DT,'filtered_release'),model,DT,RATE);trace[index-1]=q
    return trace,(time.perf_counter()-started)/STEPS


def green_strain(backend,displacement,chunk=4096):
    """Maximum principal Green-Lagrange strain and minimum det F at the 14 quadrature points."""
    largest=-np.inf;smallest=np.inf
    for start in range(0,len(backend.cells),chunk):
        cells=backend.cells[start:start+chunk];grad=np.einsum('qnr,era->eqna',backend.derivatives,backend.gl[start:start+chunk])
        f=np.eye(3)+np.einsum('ena,eqnb->eqab',displacement[cells],grad)
        e=.5*(np.einsum('eqka,eqkb->eqab',f,f)-np.eye(3))
        largest=max(largest,float(np.linalg.eigvalsh(e)[...,-1].max()));smallest=min(smallest,float(np.linalg.det(f).min()))
    return largest,smallest


def run(patient=52,force=False):
    tag=f'patient{patient}';candidate=json.loads((NEW/f'{tag}_P2_candidate_validation.json').read_text(encoding='utf-8'))
    if candidate.get('state')!='complete' and not force:
        raise RuntimeError('Candidate validation is still running; this analysis needs the memory it uses')
    level=NEW/f"{tag}_P2_level{candidate['spatial_reference_level']}.npz";model_path=NEW/f'{tag}_P2_reduced_candidate.npz'
    trace_path=NEW/f'{tag}_P2_time_240.npy'
    if candidate.get('model_sha256')!=sha(model_path) or candidate.get('source_reference_sha256')!=sha(level):
        raise RuntimeError('Model or reference differs from the validated candidate')
    with np.load(level) as data:
        args=tuple(data[k] for k in ('corner_rest','corner_tets','corner_faces','corner_fixed'))
        statics=data['displacements'];pressures=data['pressures']
    backend=QuadraticStVK(*args,defer_runtime_buffers=True);mass=CachedConsistentMass(backend)
    free=(np.flatnonzero(~backend.fixed)[:,None]*3+np.arange(3)).ravel()
    with np.load(model_path) as data:
        phi=data['shapes'];model={k:data[k] for k in ('k','cubic','quartic','f0','f1','f2')}
    rank=phi.shape[1];fem=np.load(trace_path,mmap_mode='r')
    if fem.shape!=(STEPS,len(free)):raise RuntimeError('Stored trace does not match the reference degrees of freedom')
    def full(values):
        out=np.zeros_like(backend.rest);out.ravel()[free]=values;return out
    gram=phi.T@np.column_stack([mass(phi[:,i].reshape(-1,3)).ravel() for i in range(rank)])
    orthogonality=float(np.linalg.norm(gram-np.eye(rank)))
    if orthogonality>1e-8:raise RuntimeError('Reduced basis is not mass-orthonormal')

    # One mass action per stored step; every reduced variant then costs only rank-sized products.
    projection=np.zeros((STEPS,rank));norm2=np.zeros(STEPS);external=np.zeros_like(backend.rest)
    forces={'inertial':np.zeros(STEPS),'damping':np.zeros(STEPS),'external':np.zeros(STEPS)};previous=[np.zeros(len(free))]*2
    decay=np.exp(-RATE*DT)
    for i in range(STEPS):
        u=full(np.asarray(fem[i]));mu=mass(u);projection[i]=phi.T@mu.ravel();norm2[i]=float(np.sum(u*mu))
        current=u.ravel()[free];velocity=(current-previous[0])/DT;old=(previous[0]-previous[1])/DT
        forces['inertial'][i]=np.linalg.norm(mass(full(velocity-old)).ravel()[free])/DT
        forces['damping'][i]=np.linalg.norm(mass(full((1-decay)*old)).ravel()[free])/DT
        pressure_operator(backend.rest+u,backend.faces,backend.face_n,backend.face_derivatives,backend.face_weights,
            10*MMHG_TO_PA*pressure_protocol((i+1)*DT,'filtered_release'),external,u,False)
        forces['external'][i]=np.linalg.norm(external.ravel()[free]);previous=[current,previous[0]]
    peak_external=float(forces['external'].max());loaded=forces['external']>=.1*peak_external

    variants=[]
    for linear in (False,True):
        for r in range(1,rank+1):
            q,seconds=simulate(truncated(model,r,linear),r)
            error2=np.maximum(np.einsum('ij,ij->i',q,q)-2*np.einsum('ij,ij->i',q,projection[:,:r])+norm2,0.)
            variants.append({'model':'linear' if linear else 'nonlinear','rank':r,
                'relative_trajectory_L2':float(np.sqrt(error2.sum()/norm2.sum())),
                'peak_error_ratio':float(np.sqrt(error2.max()/norm2.max())),
                'python_seconds_per_step':seconds,'_trace':q})
    fem_peak=int(np.argmax(norm2));u_peak=full(np.asarray(fem[fem_peak]))
    fem_strain,fem_jacobian=green_strain(backend,u_peak);nodal_peak=float(np.linalg.norm(u_peak,axis=1).max())
    for item in variants:
        if item['rank']!=rank:continue
        worst=0.
        for i in range(STEPS):
            delta=(phi@item['_trace'][i]).reshape(-1,3)-full(np.asarray(fem[i]));worst=max(worst,float(np.linalg.norm(delta,axis=1).max()))
        strain,jacobian=green_strain(backend,(phi@item['_trace'][fem_peak]).reshape(-1,3))
        item.update(maximum_nodal_error_over_peak_nodal_displacement=worst/nodal_peak,
            peak_step_max_principal_green_strain=strain,peak_step_minimum_jacobian=jacobian)
    for item in variants:item.pop('_trace')

    def mass_relative(a,b):
        d=a-b;return float(np.sqrt(max(np.sum(d*mass(d)),0.)/np.sum(b*mass(b))))
    quasi=[]
    for index in range(1,STEPS+1):
        scale=pressure_protocol(index*DT,'filtered_release');match=np.flatnonzero(np.isclose(pressures,10*scale,atol=1e-12))
        if len(match) and scale>0:
            quasi.append({'time_s':index*DT,'pressure_increment_mmhg':10*scale,'phase':'loading' if index*DT<.3 else 'hold' if index*DT<=.55 else 'unloading',
                'dynamic_vs_static_relative':mass_relative(full(np.asarray(fem[index-1])),statics[int(match[0])])})
    hysteresis=[]
    for p in (2.5,5.,7.5):
        steps=[i for i in range(1,STEPS+1) if np.isclose(10*pressure_protocol(i*DT,'filtered_release'),p)]
        if len(steps)>=2:
            hysteresis.append({'pressure_increment_mmhg':p,'loading_time_s':steps[0]*DT,'unloading_time_s':steps[-1]*DT,
                'unloading_vs_loading_relative':mass_relative(full(np.asarray(fem[steps[-1]-1])),full(np.asarray(fem[steps[0]-1])))})
    temporal=json.loads((NEW/f'{tag}_P2_time_convergence.json').read_text(encoding='utf-8'))
    result={'patient_id':patient,'source_trace':trace_path.name,'source_time_convergence_signature':temporal.get('signature'),
        'source_time_convergence_passed':temporal.get('passed'),'model_sha256':candidate['model_sha256'],
        'candidate_state':candidate.get('state'),'candidate_passed':candidate.get('passed'),
        'norm':'consistent_mass_volume_L2 on free DOFs','cycle':'stored cycle 1, 10 mmHg increment, filtered_release, 240 Hz',
        'pressure_is_increment_above_reference_state':True,'damping_rate_per_second_assumed':RATE,
        'basis_mass_orthogonality_error':orthogonality,'fem_peak_step':fem_peak+1,
        'fem_peak_max_principal_green_strain':fem_strain,'fem_peak_minimum_jacobian':fem_jacobian,
        'fem_peak_max_nodal_displacement_m':nodal_peak,'reduced_variants':variants,
        'forces_normalised_by_peak_external_force':{
            'peak_external_force_N':peak_external,
            'max_inertial_over_peak_external':float(forces['inertial'].max()/peak_external),
            'max_damping_over_peak_external':float(forces['damping'].max()/peak_external),
            'loaded_steps_max_inertial_over_same_step_external':float((forces['inertial'][loaded]/forces['external'][loaded]).max()),
            'loaded_threshold':'external force >= 10% of its peak'},
        'dynamic_vs_static':quasi,'unloading_vs_loading':hysteresis,
        'claims':{'human_tissue_validation':False,'dynamic_regime_beyond_this_input':False}}
    path=NEW/f'{tag}_P2_rom_envelope.json';path.write_text(json.dumps(result,indent=2),encoding='utf-8');return result


def main():
    p=argparse.ArgumentParser();p.add_argument('--patient',type=int,default=52)
    p.add_argument('--force',action='store_true',help='Run before the candidate validation finishes (memory contention)')
    a=p.parse_args();result=run(a.patient,a.force)
    print(json.dumps({k:v for k,v in result.items() if k not in ('reduced_variants','dynamic_vs_static')},indent=2))
    for item in result['reduced_variants']:print(json.dumps(item))


if __name__=='__main__':main()
