"""Peak-normalized force residual of the validated reduced model over the five candidate cycles.

The residual is the candidate's definition, unchanged: full P2 internal minus current-area pressure
force plus the damped implicit-Euler inertia, evaluated on the reduced field (free DOFs, Euclidean).
Only the denominator differs:
  candidate (stored)       residual / (|f_ext| + |f_inertia|) at the same step, maximum over steps with |f_ext| > 1e-8 N
  peak-normalized (new)    residual / max over all steps of |f_ext|
The candidate maximum is recomputed as a consistency check against the stored value.
"""
import json,time
import numpy as np
from .p2_spatial_campaign import NEW
from .p2_fem import QuadraticStVK
from .nonlinear_reduced import step
from .patient_reduced import pressure_protocol
from .vtk_loader import MMHG_TO_PA
from .p2_rom_envelope import sha

AMPLITUDES=(10.,10.,3.5,8.75,5.);DT,RATE=1/240,5.


def run(patient=52,cycles=5):
    tag=f'patient{patient}';candidate=json.loads((NEW/f'{tag}_P2_candidate_validation.json').read_text(encoding='utf-8'))
    level=NEW/f"{tag}_P2_level{candidate['spatial_reference_level']}.npz";model_path=NEW/f'{tag}_P2_reduced_candidate.npz'
    if candidate.get('passed') is not True or candidate['model_sha256']!=sha(model_path) or candidate['source_reference_sha256']!=sha(level):
        raise RuntimeError('Inputs differ from the validated candidate')
    with np.load(level) as data:args=tuple(data[k] for k in ('corner_rest','corner_tets','corner_faces','corner_fixed'))
    b=QuadraticStVK(*args);free=(np.flatnonzero(~b.fixed)[:,None]*3+np.arange(3)).ravel()
    with np.load(model_path) as data:phi=data['shapes'];model={k:data[k] for k in ('k','cubic','quartic','f0','f1','f2')}
    rank=phi.shape[1];mass_phi=np.column_stack([b.mass_action(phi[:,i].reshape(-1,3)).ravel() for i in range(rank)])
    n=cycles*240;residual=np.zeros(n);external=np.zeros(n);inertial=np.zeros(n);scales=np.zeros(n)
    q=np.zeros(rank);velocity=q.copy();started=time.perf_counter()
    for index in range(1,n+1):
        amplitude=AMPLITUDES[((index-1)//240)%5];scale=amplitude/10*pressure_protocol((index%240)*DT,'filtered_release')
        old=q.copy();oldv=velocity.copy();q,velocity,_=step(q,velocity,scale,model,DT,RATE);field=(phi@q).reshape(-1,3)
        _,g,_=b.evaluate(field,10*MMHG_TO_PA*scale);inertia=(mass_phi@(q-old-np.exp(-RATE*DT)*DT*oldv)/DT**2).reshape(-1,3)
        i=index-1;residual[i]=np.linalg.norm((g+inertia).ravel()[free]);external[i]=np.linalg.norm(b.external.ravel()[free])
        inertial[i]=np.linalg.norm(inertia.ravel()[free]);scales[i]=scale
        if index%240==0:print(json.dumps({'stage':'force_normalized','completed_steps':index,'seconds':time.perf_counter()-started}),flush=True)
    peak=float(external.max());loaded=external>1e-8;strong=external>=.1*peak
    candidate_ratio=residual/np.maximum(external+inertial,1e-8)
    per_cycle=[{'cycle':c+1,'amplitude_mmhg':AMPLITUDES[c%5],
        'maximum_residual_over_peak_external':float(residual[c*240:(c+1)*240].max()/peak),
        'maximum_residual_over_cycle_peak_external':float(residual[c*240:(c+1)*240].max()/max(external[c*240:(c+1)*240].max(),1e-30))} for c in range(cycles)]
    result={'patient_id':patient,'model_sha256':candidate['model_sha256'],'steps':n,'cycles':cycles,
        'residual_definition':'|f_int(phi q) - f_pressure(phi q) + inertia| on free DOFs (Euclidean), candidate definition',
        'peak_external_force_N':peak,
        'peak_normalized':{'maximum_residual_over_peak_external':float(residual.max()/peak),
            'RMS_residual_over_peak_external':float(np.sqrt(np.mean(residual**2))/peak),
            'step_of_maximum':int(residual.argmax())+1,'per_cycle':per_cycle},
        'same_step_ratio_restricted_to_external_at_least_10pct_of_peak':float(candidate_ratio[strong].max()),
        'consistency_check':{'recomputed_candidate_maximum_loaded_ratio':float(candidate_ratio[loaded].max()),
            'stored_candidate_maximum_loaded_ratio':candidate['maximum_loaded_force_residual'],
            'step_of_recomputed_maximum':int(np.flatnonzero(loaded)[candidate_ratio[loaded].argmax()])+1,
            'external_at_that_step_over_peak':float(external[np.flatnonzero(loaded)[candidate_ratio[loaded].argmax()]]/peak)},
        'wall_seconds':time.perf_counter()-started}
    np.savez_compressed(NEW/f'{tag}_P2_force_residual_steps.npz',residual=residual,external=external,inertial=inertial,scale=scales)
    (NEW/f'{tag}_P2_force_normalized.json').write_text(json.dumps(result,indent=2),encoding='utf-8');return result


if __name__=='__main__':print(json.dumps(run(),indent=2),flush=True)
