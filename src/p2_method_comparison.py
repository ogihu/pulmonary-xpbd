"""Fair method comparison on one protocol: full FEM, linear ROM, nonlinear ROM, XPBD.

Every method is described by the same fields: input, step, initial state, accuracy metric and
its reference, online physics time per step, display time per frame, offline cost. Physics and
display are never summed into one number. A method without a measurement under this protocol is
reported as not measured; numbers from other protocols are listed separately as not comparable.

  python -m src.p2_method_comparison --plan    write the protocol and collected fields, no timing
  python -m src.p2_method_comparison           also time the Python reduced steps (run when idle)
"""
import argparse,json,time
from pathlib import Path
import numpy as np
from .p2_spatial_campaign import NEW
from .nonlinear_reduced import step
from .patient_reduced import pressure_protocol
from .p2_rom_envelope import sha

ROOT=Path(__file__).resolve().parents[2];DT,RATE,STEPS=1/240,5.,240
PROTOCOL={'input':'10-mmHg increment, filtered_release, one cycle (1 s)','dt_s':DT,'steps':STEPS,'initial_state':'rest at t = 0',
    'accuracy':'mass-norm relative trajectory L2 against the 240-Hz FEM (same step); 960-Hz-normalized values from p2_matched_timestep',
    'online_physics':'per-step wall time, median/p95/p99/max, physics only','display':'per-frame surface reconstruction, separate',
    'offline':'patient52_P2_offline_cost.json','next_input':'new waveform without full depressurization (T13), same fields'}
LINEAR_ZEROED=('cubic','quartic','f1','f2')


def quantiles(values):
    v=np.asarray(values);return {'median_ms':float(np.median(v)*1e3),'p95_ms':float(np.quantile(v,.95)*1e3),
        'p99_ms':float(np.quantile(v,.99)*1e3),'max_ms':float(v.max()*1e3),'samples':int(v.size)}


def time_reduced(model,rank,repeats=20):
    samples=[]
    for _ in range(repeats):
        q=np.zeros(rank);v=q.copy()
        for index in range(1,STEPS+1):
            scale=pressure_protocol(index*DT,'filtered_release');t=time.perf_counter();q,v,_=step(q,v,scale,model,DT,RATE);samples.append(time.perf_counter()-t)
    return quantiles(samples)


def read(path):
    p=ROOT/path;return json.loads(p.read_text(encoding='utf-8')) if p.is_file() else None


def utc():
    from datetime import datetime,timezone
    return datetime.now(timezone.utc)


def contract(conditions,fem,rom_session,max_gap_minutes=15):
    """Reasons why the three timings are not one same-condition comparison; empty when they are.

    A missing condition is a reason, never filled in. Equal accuracy is not implied."""
    from datetime import datetime
    reasons=[]
    keys=sorted(set().union(*(c.keys() for c in conditions.values())))
    for key in keys:
        values={m:c.get(key) for m,c in conditions.items()}
        if any(v is None for v in values.values()):reasons.append(f'condition {key} missing for '+', '.join(m for m,v in values.items() if v is None))
        elif len({json.dumps(v,sort_keys=True) for v in values.values()})>1:reasons.append(f'condition {key} differs between methods')
    if not fem:reasons.append('no credited isolated FEM timing')
    else:
        if fem.get('single_session') is not True:reasons.append('FEM timing is not one uninterrupted session')
        if fem.get('contention_observed') is not False or fem.get('low_memory_observed') is not False:reasons.append('FEM timing saw contention or low memory')
    if not rom_session:reasons.append('ROM steps not re-timed in this run')
    else:
        if rom_session['other_p2_python_pids_before'] or rom_session['other_p2_python_pids_after']:reasons.append('competing p2 process during ROM timing')
        if fem and fem.get('end_utc'):
            gap=(datetime.fromisoformat(rom_session['start_utc'])-datetime.fromisoformat(fem['end_utc'])).total_seconds()/60
            if not 0<=gap<=max_gap_minutes:reasons.append(f'ROM timing started {gap:.1f} min after the FEM timing (limit {max_gap_minutes})')
    return reasons


def run(patient=52,plan=False):
    tag=f'patient{patient}';results=NEW.relative_to(ROOT).as_posix()
    candidate=read(f'{results}/{tag}_P2_candidate_validation.json');linear=read(f'{results}/{tag}_P2_rom_linearization.json')
    matched=read(f'{results}/{tag}_P2_matched_timestep.json');offline=read(f'{results}/{tag}_P2_offline_cost.json')
    unity=read('PulseXPBD_Standalone/P2Candidate/patient_52_P2_agreement.json');player=read('PulseXPBD_Standalone/P2Candidate/profiles/summary.json')
    timing=read(f'{results}/{tag}_P2_fem_online_timing.json');temporal=read(f'{results}/{tag}_P2_time_convergence.json') or {}
    isolated=timing if timing and timing.get('credited') is True and timing.get('level_sha256')==temporal.get('source_reference_sha256') \
        and timing.get('streamed_GPU_sha256')==temporal.get('streamed_GPU_sha256') else None
    model_path=NEW/f'{tag}_P2_reduced_candidate.npz'
    if candidate['model_sha256']!=sha(model_path):raise RuntimeError('Model differs from the validated candidate')
    rows=lambda name:next((r for r in (linear or {}).get('variants',[]) if r['variant']==name),None)
    methods={
        'full_FEM':{'accuracy':'reference (0 by definition at the same step)',
            'accuracy_960_normalized':(matched or {}).get('normalized_by_FEM960_trajectory',{}).get('all') if matched else 'pending (T04)',
            'online_physics':{**({'isolated':{'source':f'{tag}_P2_fem_online_timing.json','backend':isolated.get('solver_backend'),
                    **isolated['physics_per_step'],'reproduction_of_stored_240Hz_trajectory':isolated['reproduction']}} if isolated else {}),
                'recorded_runs_not_isolated':{'dynamic_validation_cycles_2_to_5_seconds_per_step':[c['wall_seconds']/240 for c in (offline or {}).get('trust',{}).get('dynamic_validation_per_cycle_seconds',[]) if c['cycle']>1],
                'includes':'FEM step plus ROM step, residual evaluation and checkpoints'}},
            'display':'not measured','offline':'none beyond mesh and setup'},
        'linear_ROM_same_basis':{'accuracy':(rows('linear') or {}).get('relative_trajectory_L2'),'online_physics':'pending timing run',
            'implementation_note':'same nonlinear step routine with the cubic, quartic and load-coupling terms set to zero; not a pre-factorized linear '
                'solver, so its time is an upper bound for an optimized linear ROM (T29 compares the same-basis linearization, not optimized methods)',
            'display':'not measured (same display path as nonlinear ROM)','offline':'same basis as nonlinear ROM; tensor cost not separated'},
        'nonlinear_ROM':{'accuracy':(rows('nonlinear') or {}).get('relative_trajectory_L2'),
            'accuracy_960_normalized':'pending (T04)' if not matched else matched['normalized_by_FEM960_trajectory']['all'],
            'online_physics':'pending timing run','unity_editor':{k:unity[k] for k in ('timing_context','physics_step','surface_reconstruction','full_reconstruction','geometry_check')} if unity else 'not available',
            'unity_player_capped':player if player else 'not available','offline':(offline or {}).get('build',{}).get('total_recorded_seconds')},
        'XPBD':{'status':'not measured under this protocol','required':'same input, step, initial state, metric; record failure to reach target accuracy'}}
    rom_session=None
    if not plan:
        from .p2_patient_pipeline import resources
        with np.load(model_path) as data:model={k:data[k] for k in ('k','cubic','quartic','f0','f1','f2')}
        rank=model['k'].shape[0];linear_model={k:(np.zeros_like(v) if k in LINEAR_ZEROED else v) for k,v in model.items()}
        before=resources(0,10**9)[1];start=utc().isoformat()
        methods['nonlinear_ROM']['online_physics']={'python':time_reduced(model,rank)}
        methods['linear_ROM_same_basis']['online_physics']={'python':time_reduced(linear_model,rank)}
        after=resources(0,10**9)[1]
        rom_session={'start_utc':start,'end_utc':utc().isoformat(),'other_p2_python_pids_before':before['other_p2_python_pids'],
            'other_p2_python_pids_after':after['other_p2_python_pids'],'available_GiB_before':before['available_GiB'],'available_GiB_after':after['available_GiB']}
    measured=lambda m:isinstance(methods[m]['online_physics'],dict) and any(k in methods[m]['online_physics'] for k in ('python','isolated'))
    completion={m:measured(m) for m in ('full_FEM','linear_ROM_same_basis','nonlinear_ROM')}
    rom_conditions={'patient_id':patient,'dt_s':DT,'steps':STEPS,'input':PROTOCOL['input'],'initial_state':PROTOCOL['initial_state'],
        'damping_rate_s':RATE,'level_sha256':temporal.get('source_reference_sha256')}
    fem_conditions={'patient_id':isolated.get('patient_id'),'dt_s':1/isolated['rate_hz'],'steps':isolated.get('steps'),'input':PROTOCOL['input']
        if isolated.get('protocol','').startswith('10-mmHg increment, filtered_release, one cycle') else isolated.get('protocol'),
        'initial_state':PROTOCOL['initial_state'] if 'rest at t = 0' in isolated.get('protocol','') else None,
        'damping_rate_s':isolated.get('damping_rate_s'),'level_sha256':isolated.get('level_sha256')} if isolated else {}
    reasons=contract({'full_FEM':fem_conditions,'linear_ROM_same_basis':rom_conditions,'nonlinear_ROM':rom_conditions},isolated,rom_session)
    result={'patient_id':patient,'model_sha256':candidate['model_sha256'],'protocol':PROTOCOL,'methods':methods,'mode':'plan' if plan else 'timed',
        'display_budget_note':('the runtime advances all pending physics steps (about 4 per 60-FPS frame) and reconstructs the surface, normals '
            'and bounds once per rendered frame; display cost is judged against the frame interval together with frame p95, p99 and maximum, '
            'not against the 4.17-ms physics step. The editor field over_dt_budget compares one reconstruction with one physics step.'),
        'T29_completion':{'measured_under_this_protocol':completion,'same_condition_reasons':reasons,'rom_timing_session':rom_session,
            'complete':all(completion.values()) and not reasons,
            'rule':'tested only when FEM, linear ROM and nonlinear ROM are all measured under the same stated conditions in one idle window; '
                'a missing condition is a reason, not a pass; ROM timing alone keeps it implemented'},
        'not_comparable_existing_numbers':{'XPBD_population_validation':'03_분석결과/07_검증_validation (P1 meshes, different protocol and metric)'},
        'timing_environment':'same machine; FEM with its validated streamed-GPU backend (src.fem_online_timing), ROMs as Python CPU steps re-timed right after it in the same idle window',
        'rules':['physics and display are reported separately','offline and online costs are reported separately','no method is credited with a value measured under another protocol']}
    path=NEW/f'{tag}_P2_method_comparison.json'
    if plan and (read(path.relative_to(ROOT).as_posix()) or {}).get('mode')=='timed':path=path.with_name(path.stem+'_plan.json')
    path.write_text(json.dumps(result,indent=2,default=str),encoding='utf-8');return result


def main():
    p=argparse.ArgumentParser();p.add_argument('--plan',action='store_true');a=p.parse_args()
    print(json.dumps(run(plan=a.plan),indent=2,default=str)[:4000],flush=True)


if __name__=='__main__':main()
