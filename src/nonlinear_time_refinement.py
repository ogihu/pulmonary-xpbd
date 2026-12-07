"""Reduced-model temporal convergence, separate from full FEM comparisons."""
import argparse,json,hashlib
import numpy as np
from .project import OUT
from .nonlinear_reduced import step,physics_recipe_digest
from .patient_reduced import DAMPING_RATE,pressure_protocol,PROBLEM_3D


def main():
    p=argparse.ArgumentParser();p.add_argument('--patients',default='9,42,52');a=p.parse_args();rows=[]
    for pid in map(int,a.patients.split(',')):
        tag=f'patient_{pid:02d}';path=OUT/(tag+'_nonlinear_enriched_model.npz')
        if not path.exists():continue
        info=json.loads((OUT/(tag+'_nonlinear_enriched.json')).read_text(encoding='utf-8'))
        if info.get('physics_recipe_sha256')!=physics_recipe_digest() or info.get('model_sha256')!=hashlib.sha256(path.read_bytes()).hexdigest():raise RuntimeError('Stale temporal model')
        saved=np.load(path);model={k:saved[k] for k in ('k','cubic','quartic','f0','f1','f2')};gram=saved['shapes'].T@saved['shapes'];rank=gram.shape[0]
        def norm_squared(values):return float(np.einsum('ti,ij,tj',values,gram,values))
        for protocol in ('filtered_release','smooth','release'):
            traces=[]
            for ratio in (1,2,4):
                dt=PROBLEM_3D.dt_seconds/ratio;q=np.zeros(rank);v=q.copy();samples=[]
                for index in range(1,240*ratio+1):
                    q,v,_=step(q,v,pressure_protocol(index*dt,protocol),model,dt,DAMPING_RATE)
                    if index%ratio==0:samples.append(q.copy())
                traces.append(np.asarray(samples))
            coarse,half,quarter=traces;denominator=norm_squared(quarter)
            rows.append({'patient_id':pid,'protocol':protocol,'model_sha256':info['model_sha256'],
                'dt_seconds':[PROBLEM_3D.dt_seconds/x for x in (1,2,4)],'coarse_vs_quarter_relative_L2':float(np.sqrt(norm_squared(coarse-quarter)/denominator)),
                'half_vs_quarter_relative_L2':float(np.sqrt(norm_squared(half-quarter)/denominator)),
                'coarse_vs_half_relative_L2':float(np.sqrt(norm_squared(coarse-half)/norm_squared(half))),
                'input_is_GUI_supported':protocol=='filtered_release','full_FEM_time_refinement':False})
            print(json.dumps(rows[-1]),flush=True)
    result={'physics_recipe_sha256':physics_recipe_digest(),'cases':rows,'full_FEM_time_refinement':False,'clinical_validation':False,
        'finest_dt_is_a_numerical_reference_not_an_exact_solution':True,'GUI_pressure_transition_seconds':.2,
        'interpretation':'detect time-step sensitivity in the fixed reduced space; independent full-space/time convergence remains distinct'}
    (OUT/'nonlinear_time_refinement.json').write_text(json.dumps(result,indent=2),encoding='utf-8')


if __name__=='__main__':main()
