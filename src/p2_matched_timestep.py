"""Separate reduction and time-step differences under one definition.

Same input (10-mmHg filtered_release cycle), same physical times (240 common steps, row = step - 1),
same initial state (rest at t = 0) and the mass norm for every pair:
  ROM(h) vs FEM(h)      reduction at a matched step, h = 240, 480, 960 Hz
  ROM(h) vs ROM(960)    time-step change of the reduced model
  FEM(h) vs FEM(960)    time-step change of the full model
Numerator: sqrt(sum ||a-b||_M^2) over the window. Two denominators, both from the 960-Hz FEM:
  normalized_by_FEM960_window      sqrt(sum ||FEM960||_M^2) over the same window
  normalized_by_FEM960_trajectory  sqrt(sum ||FEM960||_M^2) over all 240 steps
So 'ROM240_vs_FEM240' is the same-step ROM-FEM difference normalized by the 960-Hz FEM, which is
not the earlier error relative to the 240-Hz FEM (also given, as relative_to_same_step_FEM_window).
Windows keep the intervals after the load-rate kinks at 0.1 and 0.3 s next to the smooth ramp and
hold. Values are not added; none is an error against tissue.
"""
import json
import numpy as np
from .p2_spatial_campaign import NEW
from .p2_fem import QuadraticStVK
from .p2_dynamic import CachedConsistentMass
from .p2_rom_envelope import STEPS,sha
from .p2_rom_linearization import rom_at_rate

RATES=(240,480,960)
WINDOWS={'all':(1,240),'after_ramp_start_0.100_0.200':(25,48),'smooth_ramp_0.200_0.300':(49,72),
    'after_ramp_end_0.300_0.400':(73,96),'hold_0.400_0.550':(97,132),'release_and_after_0.550_1.000':(133,240)}


def run(patient=52):
    tag=f'patient{patient}';candidate=json.loads((NEW/f'{tag}_P2_candidate_validation.json').read_text(encoding='utf-8'))
    level=NEW/f"{tag}_P2_level{candidate['spatial_reference_level']}.npz";model_path=NEW/f'{tag}_P2_reduced_candidate.npz'
    if candidate.get('passed') is not True or candidate['model_sha256']!=sha(model_path) or candidate['source_reference_sha256']!=sha(level):
        raise RuntimeError('Inputs differ from the validated candidate')
    from .p2_gate import stored_histories
    problems=stored_histories(patient)
    if problems:raise RuntimeError('; '.join(problems))
    with np.load(level) as data:args=tuple(data[k] for k in ('corner_rest','corner_tets','corner_faces','corner_fixed'))
    backend=QuadraticStVK(*args,defer_runtime_buffers=True);mass=CachedConsistentMass(backend)
    free=(np.flatnonzero(~backend.fixed)[:,None]*3+np.arange(3)).ravel()
    with np.load(model_path) as data:phi=data['shapes'];model={k:data[k] for k in ('k','cubic','quartic','f0','f1','f2')}
    rank=phi.shape[1];fem={hz:np.load(NEW/f'{tag}_P2_time_{hz}.npy',mmap_mode='r') for hz in RATES}
    if any(len(f)!=STEPS for f in fem.values()):raise RuntimeError('Stored histories are not on the 240 common steps')
    def full(values):
        out=np.zeros_like(backend.rest);out.ravel()[free]=values;return out
    def norm2(values):
        u=full(values);return float(np.sum(u*mass(u)))
    projection={hz:np.zeros((STEPS,rank)) for hz in RATES};reference=np.zeros(STEPS)
    fem_diff={hz:np.zeros(STEPS) for hz in RATES[:-1]}
    for i in range(STEPS):
        rows={hz:np.asarray(fem[hz][i]) for hz in RATES}
        for hz in RATES:projection[hz][i]=phi.T@mass(full(rows[hz])).ravel()
        reference[i]=norm2(rows[960])
        for hz in RATES[:-1]:fem_diff[hz][i]=norm2(rows[hz]-rows[960])
    fem_norm={hz:np.array([norm2(np.asarray(fem[hz][i])) for i in range(STEPS)]) for hz in RATES[:-1]};fem_norm[960]=reference
    rom={hz:rom_at_rate(model,rank,hz) for hz in RATES}
    def rom_vs_fem(hz):
        q,b=rom[hz],projection[hz];return np.maximum(np.einsum('ij,ij->i',q,q)-2*np.einsum('ij,ij->i',q,b)+fem_norm[hz],0.)
    series={**{f'ROM{hz}_vs_FEM{hz}':rom_vs_fem(hz) for hz in RATES},
        **{f'ROM{hz}_vs_ROM960':np.sum((rom[hz]-rom[960])**2,axis=1) for hz in RATES[:-1]},
        **{f'FEM{hz}_vs_FEM960':fem_diff[hz] for hz in RATES[:-1]}}
    window_table={};trajectory_table={};same_step={}
    for window,(first,last) in WINDOWS.items():
        s=slice(first-1,last)
        window_table[window]={name:float(np.sqrt(v[s].sum()/reference[s].sum())) for name,v in series.items()}
        trajectory_table[window]={name:float(np.sqrt(v[s].sum()/reference.sum())) for name,v in series.items()}
        same_step[window]={f'ROM{hz}_vs_FEM{hz}':float(np.sqrt(series[f'ROM{hz}_vs_FEM{hz}'][s].sum()/fem_norm[hz][s].sum())) for hz in RATES}
    stored=json.loads((NEW/f'{tag}_P2_time_convergence.json').read_text(encoding='utf-8'))
    result={'patient_id':patient,'model_sha256':candidate['model_sha256'],'time_convergence_signature':stored['signature'],
        'conditions':'same input, physical times (240 common steps) and rest initial state; consistent-mass norm',
        'normalized_by_FEM960_window':window_table,'normalized_by_FEM960_trajectory':trajectory_table,
        'relative_to_same_step_FEM_window':same_step,'windows_step240':{k:list(v) for k,v in WINDOWS.items()},
        'per_step_peak_ratio_normalized_by_FEM960_peak':{name:float(np.sqrt(v.max()/reference.max())) for name,v in series.items()},
        'cross_check_stored_FEM_trajectory_L2_to_960':dict(zip(('240','480'),stored['relative_trajectory_L2_to_960'])),
        'not_additive':True,'not_an_error_against_tissue':True}
    (NEW/f'{tag}_P2_matched_timestep.json').write_text(json.dumps(result,indent=2),encoding='utf-8');return result


if __name__=='__main__':print(json.dumps(run(),indent=2),flush=True)
