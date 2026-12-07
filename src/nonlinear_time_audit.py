from pathlib import Path
import json
import numpy as np
from .nonlinear_reduced import step
from .patient_reduced import PROBLEM_3D,DAMPING_RATE,pressure_protocol


def main():
    out=Path(__file__).resolve().parents[2]/'03_분석결과'/'09_verified_upgrade'
    data=np.load(out/'patient_09_nonlinear_enriched_model.npz');model={k:data[k] for k in ('k','cubic','quartic','f0','f1','f2')};rank=model['k'].shape[0]
    traces=[]
    for subdivisions in (1,2,4):
        dt=PROBLEM_3D.dt_seconds/subdivisions;q=np.zeros(rank);v=q.copy();trace=[]
        for index in range(1,240*subdivisions+1):
            q,v,_=step(q,v,pressure_protocol(index*dt,'filtered_release'),model,dt,DAMPING_RATE)
            if index%subdivisions==0:trace.append(q.copy())
        traces.append(np.asarray(trace))
    coarse,half,fine=traces;reference=max(np.linalg.norm(fine),1e-30)
    result={'patient_id':9,'protocol':'filtered_release','scope':'identical_nonlinear_reduced_space_temporal_refinement_not_fine_full_FEM',
            'dt_seconds':PROBLEM_3D.dt_seconds,'coarse_vs_quarter_dt_mass_norm_relative':float(np.linalg.norm(coarse-fine)/reference),
            'half_vs_quarter_dt_mass_norm_relative':float(np.linalg.norm(half-fine)/reference)}
    (out/'nonlinear_reduced_time_audit.json').write_text(json.dumps(result,indent=2),encoding='utf-8');print(json.dumps(result,indent=2))


if __name__=='__main__':main()
