from pathlib import Path
import json
import numpy as np
from .patient_reduced import modal_step,pressure_protocol,PROBLEM_3D


def main():
    out=Path(__file__).resolve().parents[2]/'03_분석결과'/'09_verified_upgrade';reports=[]
    for patient in (9,42):
        data=np.load(out/f'patient_{patient:02d}_3d_basis.npz')
        model={key:data[key] for key in ('shapes','values','modal_force')};model['dt']=PROBLEM_3D.dt_seconds
        cases=[]
        for kind in ('smooth','ramp','release','filtered_release'):
            trajectories=[]
            for subdivisions in (1,2,4):
                dt=model['dt']/subdivisions;q=np.zeros(len(model['values']));v=q.copy();trace=[]
                for index in range(1,240*subdivisions+1):
                    q,v=modal_step(q,v,pressure_protocol(index*dt,kind),model,dt=dt)
                    if index%subdivisions==0:trace.append(q.copy())
                trajectories.append(np.asarray(trace))
            # Mass-normalized displacement measure; the physical basis is fixed.
            coarse,fine,finest=trajectories;den=max(np.linalg.norm(finest),1e-30)
            cases.append({'protocol':kind,'coarse_vs_quarter_dt_mass_norm_relative':float(np.linalg.norm(coarse-finest)/den),
                          'half_vs_quarter_dt_mass_norm_relative':float(np.linalg.norm(fine-finest)/den)})
        reports.append({'patient_id':patient,'cases':cases})
    result={'scope':'time_refinement_on_identical_reduced_basis_not_fine_step_full_FEM',
            'dt_seconds':PROBLEM_3D.dt_seconds,'contact_validated':False,'patients':reports}
    (out/'reduced_time_audit.json').write_text(json.dumps(result,indent=2),encoding='utf-8');print(json.dumps(result,indent=2))


if __name__=='__main__':main()
