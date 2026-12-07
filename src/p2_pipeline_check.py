"""Compare the patient-parameterised pipeline (tag check_patient52) with the stored, signed patient-52 results.

Pre-declared criterion: every FEM field, ROM basis/tensor and per-step residual agrees with the stored value
to a relative difference <= 1e-6 (below solver-tolerance effects, four orders below the 1 % acceptance rule).
Also checked: resume from a checkpoint, stop on a memory budget, separate folders, and that no stored
patient-52 file was modified during the check.
"""
import json,re
from datetime import datetime
from pathlib import Path
import numpy as np
from .p2_patient_pipeline import PIPELINE,NEW,RECORDS,pipeline_digest,read,write,file_sha
from .extended_reference_run import EXT

TOLERANCE=1e-6


def relative(a,b):
    a=np.asarray(a,dtype=float);b=np.asarray(b,dtype=float)
    return float(np.linalg.norm(a-b)/max(np.linalg.norm(b),1e-300))


def row(name,value,extra=None):
    return {'item':name,'relative_difference':value,'agrees':bool(value<=TOLERANCE),**(extra or {})}


def run():
    folder=PIPELINE/'check_patient52';rows=[];notes={}
    chain=read(folder/'chain.json');log=(PIPELINE/'check_patient52_chain.log').read_text(encoding='utf-8-sig',errors='replace')
    stamp=re.sub(r'(\.\d{6})\d+',r'\1',log.splitlines()[0].split(' ',1)[1].strip())
    started=datetime.fromisoformat(stamp).timestamp()
    with np.load(folder/'P1_level0.npz') as new,np.load(EXT/'patient52_mesh_level0.npz') as old:
        same=all(np.array_equal(new[k],old[k]) for k in ('rest','tets','faces','fixed'))
        rows.append(row('P1 mesh, faces, fixed nodes (exact equality)',0. if same else 1.))
        rows.append(row('P1 static displacement at 10 mmHg',relative(new['displacement'],old['displacement'])))
        rows.append(row('P1 lumped mass',relative(new['mass'],old['mass'])))
    with np.load(folder/'P2_level0.npz') as new,np.load(NEW/'patient52_P2_level0.npz') as old:
        same=all(np.array_equal(new[k],old[k]) for k in ('corner_rest','corner_tets','corner_faces','corner_fixed','rest','cells','faces','fixed'))
        rows.append(row('P2 level-0 geometry (exact equality)',0. if same else 1.))
        for i,p in enumerate(old['pressures']):rows.append(row(f'P2 level-0 static displacement {p:g} mmHg',relative(new['displacements'][i],old['displacements'][i])))
    time_record=read(folder/RECORDS['time']);stored_time=read(NEW/'patient52_P2_time_convergence.json')
    for key in ('relative_volume_L2_solver_correction','computed_field_refinement_triangle_bound'):
        rows.append(row(f'reference solver precision: {key}',relative(time_record['reference_solver_precision'][key],stored_time['reference_solver_precision'][key]),
            {'new':time_record['reference_solver_precision'][key],'stored':stored_time['reference_solver_precision'][key]}))
    new_trace=np.load(folder/'P2_time_240.npy',mmap_mode='r');old_trace=np.load(NEW/'patient52_P2_time_240.npy',mmap_mode='r')
    end=int(time_record.get('end_step',0))
    for step in range(25,end+1):rows.append(row(f'FEM 240 Hz displacement, step {step} (t={step/240:.5f} s)',relative(new_trace[step-1],old_trace[step-1])))
    notes['time_resumed_from_step']=time_record.get('resumed_from_step_by_rate',{}).get('240')
    candidate=read(folder/RECORDS['candidate']);stored=read(NEW/'patient52_P2_candidate_validation.json')
    with np.load(folder/'P2_reduced_candidate.npz') as new,np.load(NEW/'patient52_P2_reduced_candidate.npz') as old:
        rows.append(row('ROM rank',0. if new['shapes'].shape==old['shapes'].shape else 1.,{'rank':int(new['shapes'].shape[1])}))
        for key in ('shapes','k','cubic','quartic','f0','f1','f2'):rows.append(row(f'ROM {key}',relative(new[key],old[key])))
    for new_static in candidate.get('static_checks',[]):
        old_static=next(r for r in stored['static_checks'] if r['pressure_mmhg']==new_static['pressure_mmhg'])
        for key in ('relative_volume_L2','full_force_residual'):
            rows.append(row(f"static {new_static['pressure_mmhg']} mmHg {key}",relative(new_static[key],old_static[key]),{'new':new_static[key],'stored':old_static[key]}))
    with np.load(folder/'P2_candidate_steps.npz') as data:steps=data['steps']
    with np.load(NEW/'patient52_P2_force_residual_steps.npz') as data:old_steps={k:data[k] for k in data.files}
    index=steps[:,0].astype(int)-1
    notes['candidate_steps_recorded']=[int(steps[0,0]),int(steps[-1,0])];notes['candidate_steps_contiguous']=bool(np.array_equal(steps[:,0],np.arange(1,len(steps)+1)))
    rows.append(row(f'ROM force residual, steps {index[0]+1}-{index[-1]+1}',relative(steps[:,3],old_steps['residual'][index])))
    rows.append(row(f'external force, steps {index[0]+1}-{index[-1]+1}',relative(steps[:,4],old_steps['external'][index])))
    # The stored 'scale' is the pressure factor; the candidate force scale is |external| + |inertial|.
    rows.append(row(f'force scale |external|+|inertial|, steps {index[0]+1}-{index[-1]+1}',
        relative(steps[:,5],old_steps['external'][index]+old_steps['inertial'][index])))
    fail=read(PIPELINE/'check_fail_patient52'/'chain.json')
    notes['budget_stop_test']={'state':fail.get('state'),'reason':fail.get('stop_reason')}
    modified=[p.name for p in NEW.glob('patient52_*') if p.is_file() and p.stat().st_mtime>=started]
    modified+=[p.name for p in EXT.glob('patient52_*') if p.is_file() and p.stat().st_mtime>=started]
    stages={k:{'state':v.get('state'),'exit_code':v.get('exit_code'),'maximum_private_GiB':v.get('maximum_private_bytes',0)/2**30,
        'elapsed_seconds':v.get('elapsed_seconds')} for k,v in chain.get('stages',{}).items()}
    behaviour={
        'resume_from_checkpoint':notes['time_resumed_from_step']==28 and candidate.get('completed_steps')==30 and notes['candidate_steps_contiguous'],
        'stop_on_memory_budget':fail.get('state')=='stopped' and 'budget' in (fail.get('stop_reason') or ''),
        'stored_patient52_files_unmodified':not modified,
        'outputs_in_separate_folder':str(folder),
        'implementation_digest_of_check':chain.get('implementation_sha256'),'current_pipeline_digest':pipeline_digest()}
    behaviour['digest_unchanged_since_check']=behaviour['implementation_digest_of_check']==behaviour['current_pipeline_digest']
    passed=all(r['agrees'] for r in rows) and all(behaviour[k] for k in ('resume_from_checkpoint','stop_on_memory_budget',
        'stored_patient52_files_unmodified','digest_unchanged_since_check'))
    result={'passed':passed,'criterion':f'relative difference <= {TOLERANCE:g} against stored patient-52 results','rows':rows,'behaviour':behaviour,
        'notes':notes,'modified_patient52_files':modified,'last_chain_stages':stages,
        'same_definitions':{'material':{'young_pa':candidate.get('young_pa'),'poisson':candidate.get('poisson')},
            'damping_rate_per_s':candidate.get('rate_per_second'),'mass':candidate.get('mass'),'pressure':candidate.get('pressure'),
            'fixed_nodes':'equal arrays (P1 and P2 geometry rows)','force_residual':'|(g+inertia)[free]| as in the candidate validation',
            'stored':{k:stored.get(k) for k in ('young_pa','poisson','rate_per_second','mass','pressure')}},
        'scope':'short reproduction (P1, P2 level 0, 240-Hz steps 25-30, ROM build, static 3.5 mmHg, ROM steps 1-30); not a new validation'}
    write(PIPELINE/'check_patient52_equivalence.json',result);return result


if __name__=='__main__':
    r=run();print(json.dumps({'passed':r['passed'],'behaviour':r['behaviour'],
        'worst':max(r['rows'],key=lambda x:x['relative_difference'])},indent=1))
