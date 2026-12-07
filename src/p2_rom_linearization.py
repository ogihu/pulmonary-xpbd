"""Separate elastic and pressure linearization in the validated reduced model, and map peak strain.

All variants share the basis, fixed ends, consistent mass, implicit Euler step, dt, damping
and input; only the named Galerkin terms are removed:
  nonlinear                         k, cubic, quartic, f0, f1, f2
  linear_elastic_follower_pressure  k, f0, f1, f2       (elastic energy truncated to quadratic)
  nonlinear_elastic_dead_pressure   k, cubic, quartic, f0 (pressure on the reference surface)
  linear                            k, f0
The reference is the stored 240-Hz full nonlinear FEM cycle. A linear full-FEM solution is
not computed here, so the linear rows measure linearization inside this basis.
The strain map is the maximum principal Green-Lagrange strain at every P2 quadrature point
of the full-FEM peak step; StVK is not claimed to be valid at the largest values.
"""
import argparse,json
import numpy as np
from .p2_spatial_campaign import NEW
from .p2_fem import QuadraticStVK
from .p2_dynamic import CachedConsistentMass
from .p2_rom_envelope import simulate,STEPS,DT,RATE,sha
from .nonlinear_reduced import step
from .patient_reduced import pressure_protocol

VARIANTS={'nonlinear':(),'linear_elastic_follower_pressure':('cubic','quartic'),
    'nonlinear_elastic_dead_pressure':('f1','f2'),'linear':('cubic','quartic','f1','f2')}


def strain_field(backend,displacement,chunk=4096):
    values=np.empty((len(backend.cells),len(backend.weights)));jac=np.empty_like(values)
    for start in range(0,len(backend.cells),chunk):
        cells=backend.cells[start:start+chunk];grad=np.einsum('qnr,era->eqna',backend.derivatives,backend.gl[start:start+chunk])
        f=np.eye(3)+np.einsum('ena,eqnb->eqab',displacement[cells],grad);e=.5*(np.einsum('eqka,eqkb->eqab',f,f)-np.eye(3))
        values[start:start+len(cells)]=np.linalg.eigvalsh(e)[...,-1];jac[start:start+len(cells)]=np.linalg.det(f)
    return values,jac


def rom_at_rate(model,rank,hz):
    """Same reduced model at a finer step, sampled at the common 1/240-s times."""
    ratio=round(hz*DT);dt=1/hz;q=np.zeros(rank);v=q.copy();trace=np.zeros((STEPS,rank))
    for index in range(1,STEPS*ratio+1):
        q,v,_=step(q,v,pressure_protocol(index*dt,'filtered_release'),model,dt,RATE)
        if index%ratio==0:trace[index//ratio-1]=q
    return trace


def run(patient=52):
    tag=f'patient{patient}';candidate=json.loads((NEW/f'{tag}_P2_candidate_validation.json').read_text(encoding='utf-8'))
    if candidate.get('state')!='complete' or candidate.get('passed') is not True:raise RuntimeError('Candidate validation has not passed')
    level=NEW/f"{tag}_P2_level{candidate['spatial_reference_level']}.npz";model_path=NEW/f'{tag}_P2_reduced_candidate.npz'
    if candidate['model_sha256']!=sha(model_path) or candidate['source_reference_sha256']!=sha(level):raise RuntimeError('Inputs differ from the validated candidate')
    with np.load(level) as data:args=tuple(data[k] for k in ('corner_rest','corner_tets','corner_faces','corner_fixed'))
    backend=QuadraticStVK(*args,defer_runtime_buffers=True);mass=CachedConsistentMass(backend)
    free=(np.flatnonzero(~backend.fixed)[:,None]*3+np.arange(3)).ravel()
    with np.load(model_path) as data:phi=data['shapes'];model={k:data[k] for k in ('k','cubic','quartic','f0','f1','f2')}
    rank=phi.shape[1];fem=np.load(NEW/f'{tag}_P2_time_240.npy',mmap_mode='r')
    def full(values):
        out=np.zeros_like(backend.rest);out.ravel()[free]=values;return out
    projection=np.zeros((STEPS,rank));norm2=np.zeros(STEPS)
    for i in range(STEPS):
        u=full(np.asarray(fem[i]));mu=mass(u);projection[i]=phi.T@mu.ravel();norm2[i]=float(np.sum(u*mu))
    best=float(np.sqrt(np.maximum(norm2-np.einsum('ij,ij->i',projection,projection),0).sum()/norm2.sum()))
    rows=[];total=norm2.sum()
    for name,zeroed in VARIANTS.items():
        reduced={k:v.copy() for k,v in model.items()}
        for key in zeroed:reduced[key][...]=0.
        q,seconds=simulate(reduced,rank)
        error2=np.maximum(np.einsum('ij,ij->i',q,q)-2*np.einsum('ij,ij->i',q,projection)+norm2,0.)
        rows.append({'variant':name,'removed_terms':list(zeroed),'rank':rank,'relative_trajectory_L2':float(np.sqrt(error2.sum()/total)),
            'peak_error_ratio':float(np.sqrt(error2.max()/norm2.max())),
            'reduced_computation_additional_difference':float(np.sqrt(np.sum((q-projection)**2)/total)),
            'python_seconds_per_step':seconds})
    timestep={}
    traces={240:simulate(model,rank)[0],**{hz:rom_at_rate(model,rank,hz) for hz in (480,960,1920)}}
    for hz,trace in traces.items():
        timestep[str(hz)]={'relative_difference_to_1920Hz_ROM':float(np.sqrt(np.sum((trace-traces[1920])**2)/total)),
            'reduced_computation_additional_difference_vs_240Hz_FEM':float(np.sqrt(np.sum((trace-projection)**2)/total))}
    peak=int(np.argmax(norm2));strain,jac=strain_field(backend,full(np.asarray(fem[peak])))
    flat=strain.ravel();weights=(backend.volume[:,None]*backend.weights[None,:]).ravel()
    order=np.argsort(flat);cumulative=np.cumsum(weights[order])/weights.sum()
    volume_quantile=lambda p:float(flat[order][np.searchsorted(cumulative,p)])
    from scipy.spatial import cKDTree
    centres=backend.original_rest[backend.corners].mean(axis=1)
    distance=cKDTree(backend.original_rest[np.flatnonzero(args[3])]).query(centres)[0];element_max=strain.max(axis=1)
    top=element_max>=np.quantile(element_max,.999);extent=float(np.ptp(backend.original_rest,axis=0).max())
    result={'patient_id':patient,'model_sha256':candidate['model_sha256'],'reference':'stored 240-Hz full nonlinear FEM cycle, 10 mmHg increment',
        'comparison':'linearization within the same basis','additive_decomposition_valid':False,
        'norm':'mass norm, ratio of trajectory sums over the 240 common steps',
        'quantities':{'best_possible_in_basis_relative_trajectory_L2':'optimal mass-orthogonal projection error: representation limit of this basis',
            'reduced_computation_additional_difference':'distance between the ROM solution and the optimal projection; includes the reduced '
                'equations, projection of the initial state, nonlinear-solve tolerance and time integration together; not attributed to one cause',
            'rom_time_step_comparison':'time-integration influence measured separately by refining the step of the same ROM',
            'identity':'relative_trajectory_L2^2 = best^2 + additional^2 (mass-orthogonal projection); this identity does not identify the cause'},
        'best_possible_in_basis_relative_trajectory_L2':best,'variants':rows,'rom_time_step_comparison':timestep,
        'linear_full_FEM_reference_computed':False,
        'strain_at_FEM_peak':{'step':peak+1,'quantity':'maximum principal Green-Lagrange strain at P2 quadrature points',
            'volume_weighted_mean':float(np.sum(flat*weights)/weights.sum()),
            'volume_quantiles':{str(p):volume_quantile(p) for p in (.5,.9,.99,.999)},'maximum':float(flat.max()),
            'volume_fraction_above':{str(t):float(weights[flat>t].sum()/weights.sum()) for t in (.05,.1,.2)},
            'minimum_quadrature_jacobian':float(jac.min()),
            'top_0.1pct_elements_distance_to_fixed_end_m':{'median':float(np.median(distance[top])),'minimum':float(distance[top].min()),
                'fraction_within_5pct_of_extent':float(np.mean(distance[top]<=.05*extent))},
            'all_elements_distance_to_fixed_end_median_m':float(np.median(distance)),'geometry_extent_m':extent},
        'claims':{'StVK_valid_at_peak_strain':False,'human_tissue_validation':False}}
    np.savez_compressed(NEW/f'{tag}_P2_peak_strain_map.npz',element_max_strain=element_max.astype(np.float32),distance_to_fixed_m=distance.astype(np.float32))
    path=NEW/f'{tag}_P2_rom_linearization.json';path.write_text(json.dumps(result,indent=2),encoding='utf-8');return result


def main():
    p=argparse.ArgumentParser();p.add_argument('--patient',type=int,default=52);a=p.parse_args()
    print(json.dumps(run(a.patient),indent=2),flush=True)


if __name__=='__main__':main()
