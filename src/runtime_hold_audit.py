"""Check settled runtime telemetry against full-FEM equilibria, not dynamics."""
import argparse,json,hashlib
import numpy as np
from .project import OUT


def main():
    p=argparse.ArgumentParser();p.add_argument('--tag',default='patient09_20min_memoryfix');a=p.parse_args()
    receipt=json.loads((OUT/(a.tag+'_receipt.json')).read_text(encoding='utf-8'));pid=receipt['patient_id'];tag=f'patient_{pid:02d}'
    saved=np.load(OUT/(tag+'_nonlinear_enriched_model.npz'));published=json.loads((OUT/(tag+'_nonlinear_export.json')).read_text(encoding='utf-8'))
    if published['model_sha256']!=hashlib.sha256((OUT/(tag+'_nonlinear_enriched_model.npz')).read_bytes()).hexdigest():raise RuntimeError('Model changed')
    rows=[];zero=[];available=[0.,1.,2.5,3.5,5.,7.5,8.75,10.]
    for line in (OUT/(a.tag+'.jsonl')).read_text(encoding='utf-8').splitlines():
        try:r=json.loads(line)
        except json.JSONDecodeError:continue
        if r['wall_seconds']<receipt['warmup_seconds'] or r['time_since_pressure_command_model_seconds']<.8:continue
        pressure=r['pressure_mmhg'];nearest=min(available,key=lambda x:abs(x-pressure))
        if abs(nearest-pressure)>1e-8:continue
        u=(saved['shapes']@np.asarray(r['q'])).reshape(-1,3)
        if nearest==0:
            zero.append({'wall_seconds':r['wall_seconds'],'maximum_node_error_mm':float(np.linalg.norm(u,axis=1).max()*1000)});continue
        expected=np.load(OUT/(tag+f'_nonlinear_full_{nearest:g}mmhg.npz'))['displacement'];delta=u-expected
        rows.append({'wall_seconds':r['wall_seconds'],'pressure_mmhg':nearest,'relative_L2_vs_static_FEM':float(np.linalg.norm(delta)/np.linalg.norm(expected)),
                     'maximum_node_error_mm':float(np.linalg.norm(delta,axis=1).max()*1000)})
    result={'patient_id':pid,'runtime_tag':a.tag,'actual_run_complete':receipt.get('state')=='complete','sample_count':len(rows),
        'maximum_relative_L2_vs_static_FEM':max((r['relative_L2_vs_static_FEM'] for r in rows),default=None),'settled_nonzero_samples':rows,'settled_zero_samples':zero,
        'dynamic_FEM_trajectory_validated':False,'clinical_validation':False,'settling_wait_model_seconds':.8,
        'interpretation':'combined ROM error and residual settling at telemetry times; not whole-transient or physical input latency validation'}
    (OUT/(a.tag+'_hold_accuracy.json')).write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps({k:v for k,v in result.items() if not isinstance(v,list)}),flush=True)


if __name__=='__main__':main()
