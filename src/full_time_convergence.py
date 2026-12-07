"""Compare full-FEM solutions on common physical sample times and one mesh."""
import json
import numpy as np
from .extended_reference_run import EXT
from .reference_provenance import reference_current


def ensure_matching_conditions(data,reports):
    keys=('young_pa','poisson','density_kg_m3','rate_per_second','pressure_increment_mmhg',
          'pressure_transition_seconds','boundary','initial_stress','physics_recipe_sha256')
    for d,r,hz in zip(data,reports,(240,480,960)):
        if not (r.get('state')=='complete' and r.get('passed') and reference_current(r)
                and r.get('dt_seconds')==1/hz and str(d['signature'])==r.get('signature')):
            raise RuntimeError('Missing, stale or mismatched full-FEM temporal reference')
        if any(r.get(k)!=reports[0].get(k) for k in keys):raise RuntimeError('Temporal comparison physics differ')
        for key in ('rest','tets','faces','fixed','mass'):
            if not np.array_equal(d[key],data[0][key]):raise RuntimeError('Temporal comparison geometry/loads/mass differ: '+key)


def main():
    cases=[]
    for patient in (52,15):
        files=[EXT/f'patient_{patient:02d}_cycles5_dt240_level0_gpu_gpu_amg_fields.npz',
               *[EXT/f'patient_{patient:02d}_cycles1_dt{hz}_level0_gpu_gpu_amg_fields.npz' for hz in (480,960)]]
        report_files=[p.with_name(p.name.replace('_fields.npz','.json')) for p in files]
        if not all(p.exists() for p in [*files,*report_files]):cases.append({'patient_id':patient,'state':'incomplete'});continue
        data=[np.load(p) for p in files];reports=[json.loads(p.read_text(encoding='utf-8')) for p in report_files]
        ensure_matching_conditions(data,reports);fields=[];times=None
        for d in data:
            mask=d['times']<=1.+1e-12;t=d['times'][mask]
            if times is None:times=t
            if not np.allclose(times,t) or not np.array_equal(d['tets'],data[0]['tets']) or not np.array_equal(d['fixed'],data[0]['fixed']):raise RuntimeError('Time convergence conditions differ')
            fields.append(d['displacements'][mask])
        mass=data[0]['mass'][None,:,None];coarse,half,fine=fields
        norm=lambda x:float(np.sqrt(np.sum(mass*x*x)))
        a=norm(coarse-fine)/norm(fine);b=norm(half-fine)/norm(fine)
        cases.append({'patient_id':patient,'state':'complete','sample_count':len(times),'dt_seconds':[1/240,1/480,1/960],
            'coarse_vs_finest_mass_L2':a,'half_vs_finest_mass_L2':b,'decreasing_change':b<a,'below_1pct':max(a,b)<=.01,
            'convergence_gate_pass':max(a,b)<=.01 and b<a,
            'full_FEM_test':True,'all_time_steps_compared':False,'exact_continuous_solution_claimed':False,'files':[p.name for p in files]})
    result={'cases':cases,'clinical_validation':False,'all_planned_complete':all(c['state']=='complete' for c in cases)}
    (EXT/'full_FEM_time_convergence.json').write_text(json.dumps(result,indent=2),encoding='utf-8');print(json.dumps(result),flush=True)


if __name__=='__main__':main()
