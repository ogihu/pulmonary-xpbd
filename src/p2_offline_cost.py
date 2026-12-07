"""Offline cost of the patient-52 P2 pipeline from recorded files only; nothing is estimated.

Categories: 'build' is needed to produce the reduced model for a new geometry; 'trust' establishes
the reference and validates the model. Values not recorded are listed as unmeasured. Durations
taken from log timestamps or file times are labelled with their source. Times are wall-clock on
this workstation; runs were not isolated from other load unless stated.
"""
import json,re
from datetime import datetime
from pathlib import Path
from .p2_spatial_campaign import NEW


def load(name):return json.loads((NEW/name).read_text(encoding='utf-8'))


def log_steps(path):
    out={}
    for line in path.read_text(encoding='utf-8').splitlines():
        try:r=json.loads(line)
        except ValueError:continue
        if r.get('stage')=='P2_candidate_dynamic_step':out[r['completed_steps']]=r['wall_seconds']
    return out


def stamps(path):
    found={}
    for line in path.read_text(encoding='utf-8',errors='replace').splitlines():
        m=re.match(r'(== (\S+)|exit \d+) (\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d)',line.strip())
        if m:found.setdefault('events',[]).append((m.group(2) or 'exit',datetime.fromisoformat(m.group(3))))
    events=found.get('events',[]);out={}
    for (name,start),(kind,stop) in zip(events[::2],events[1::2]):out[name]=(stop-start).total_seconds()
    return out


def run(patient=52):
    tag=f'patient{patient}';spatial=load(f'{tag}_P2_spatial_convergence.json');candidate=load(f'{tag}_P2_candidate_validation.json')
    time=load(f'{tag}_P2_time_convergence.json');requal=load(f'{tag}_P2_spatial_requalification.json')
    level=spatial['current_level'];case=next(c for c in spatial['cases'] if c['level']==level)
    training=[{'pressure_mmhg':p['pressure_mmhg'],'wall_seconds':p['wall_seconds'],'newton_iterations':p.get('newton_iterations')} for p in case['pressure_cases']]
    steps=log_steps(NEW/f'{tag}_P2_candidate_run.log')
    cycles=[{'cycle':c//240,'wall_seconds':steps[c]-steps.get(c-240,0.)} for c in range(240,1201,240) if c in steps and (c-240==0 or c-240 in steps)]
    files={hz:(NEW/f'{tag}_P2_time_{hz}_checkpoint.npz').stat().st_mtime for hz in (240,480,960)}
    started=(NEW/f'{tag}_P2_time_streamed_run.pid').stat().st_mtime
    analyses=stamps(NEW/'p2_after_probes.log')
    result={'patient_id':patient,'model_sha256':candidate['model_sha256'],'machine':'this workstation (16 GB RAM, 8 GB GPU)',
        'build':{
            'training_static_snapshots':{'source':f'{tag}_P2_spatial_convergence.json cases[level={level}]','level_setup_seconds':case['setup_seconds'],
                'solves':training,'total_seconds':sum(t['wall_seconds'] for t in training),
                'note':'static solves of the accepted spatial level, reused as ROM training data; solver backend of that run is not recorded in the file'},
            'reference_setup_seconds':candidate['reference_setup_seconds'],'dynamic_load_vector_seconds':candidate['dynamic_load_vector_seconds'],
            'basis_and_polynomial_seconds':candidate['basis_and_polynomial_seconds'],
            'unmeasured':['Unity export','peak memory of basis and polynomial construction','storage I/O separately']},
        'trust':{
            'spatial_convergence_total_seconds':spatial['elapsed_wall_seconds'],
            'spatial_convergence_overlaps_training_snapshots':True,
            'spatial_requalification_seconds':requal.get('elapsed_seconds'),
            'time_convergence_240_480_960_total_seconds':time['elapsed_wall_seconds'],
            'time_convergence_per_rate_from_file_times_seconds':{'240':files[240]-started,'480':files[480]-files[240],'960':files[960]-files[480],
                'source':'checkpoint file modification times; include initialization and saving; not a recorded measurement'},
            'heldout_static_checks':[{'pressure_mmhg':s['pressure_mmhg'],'full_FEM_wall_seconds':s['full_FEM']['wall_seconds']} for s in candidate['static_checks']],
            'dynamic_validation_wall_seconds':candidate['dynamic_wall_seconds_current_segment'],
            'dynamic_validation_per_cycle_seconds':cycles,
            'dynamic_validation_note':'cycle 1 reuses the stored 240-Hz FEM trace (ROM and residual evaluation only); cycles 2-5 include full FEM steps, ROM step, residual evaluation and checkpoints',
            'post_validation_analyses_seconds_from_log_timestamps':analyses},
        'not_additive_to_a_single_cost':'build and trust overlap (training snapshots are part of the spatial convergence run)'}
    result['build']['total_recorded_seconds']=(case['setup_seconds']+result['build']['training_static_snapshots']['total_seconds']
        +candidate['reference_setup_seconds']+candidate['dynamic_load_vector_seconds']+candidate['basis_and_polynomial_seconds'])
    (NEW/f'{tag}_P2_offline_cost.json').write_text(json.dumps(result,indent=2),encoding='utf-8');return result


if __name__=='__main__':print(json.dumps(run(),indent=2),flush=True)
