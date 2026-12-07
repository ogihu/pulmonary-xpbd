"""Candidate comparison on archived FEM samples, never whole-trajectory claims."""
from pathlib import Path
import argparse,json,hashlib
import numpy as np
from .project import OUT
from .nonlinear_reduced import step,physics_recipe_digest
from .patient_reduced import PROBLEM_3D,DAMPING_RATE,pressure_protocol


def main():
    p=argparse.ArgumentParser();p.add_argument('--patient',type=int,default=42);a=p.parse_args();tag=f'patient_{a.patient:02d}'
    path=OUT/f'{tag}_nonlinear_candidate_model.npz';saved=np.load(path);meta=json.loads((OUT/f'{tag}_nonlinear_candidate.json').read_text(encoding='utf-8'))
    if meta['physics_recipe_sha256']!=physics_recipe_digest() or meta['model_sha256']!=hashlib.sha256(path.read_bytes()).hexdigest():raise RuntimeError('Stale candidate')
    samples={}
    for sample_path in sorted(OUT.glob(f'{tag}_full_FEM_sample_*.npz')):
        sample=np.load(sample_path)
        if str(sample['physics_recipe_sha256'])!=physics_recipe_digest():raise RuntimeError('Stale full FEM sample')
        samples[int(sample['index'])]=sample['u']
    if not samples:raise RuntimeError('No full FEM samples captured')
    model={k:saved[k] for k in ('k','cubic','quartic','f0','f1','f2')};q=np.zeros(saved['shapes'].shape[1]);v=q.copy();rows=[];err2=ref2=0.
    for index in range(1,max(samples)+1):
        q,v,_=step(q,v,pressure_protocol(index*PROBLEM_3D.dt_seconds,'filtered_release'),model,PROBLEM_3D.dt_seconds,DAMPING_RATE)
        if index not in samples:continue
        u=(saved['shapes']@q)[saved['free']];expected=samples[index];error=float(np.linalg.norm(u-expected));norm=float(np.linalg.norm(expected));err2+=error**2;ref2+=norm**2
        rows.append({'step':index,'time_seconds':index*PROBLEM_3D.dt_seconds,'error_L2_m':error,'reference_L2_m':norm})
    result={'patient_id':a.patient,'candidate_model_sha256':meta['model_sha256'],'sample_count':len(rows),'rows':rows,
        'relative_L2_at_available_samples':float(np.sqrt(err2/max(ref2,1e-30))),'complete_240_step_trajectory_error':False,
        'missing_reference_steps':240-len(rows),'all_reference_steps_captured':len(rows)==240,'runtime_published':False,'clinical_validation':False}
    (OUT/f'{tag}_candidate_sampled_transient.json').write_text(json.dumps(result,indent=2),encoding='utf-8');print(json.dumps(result),flush=True)


if __name__=='__main__':main()
