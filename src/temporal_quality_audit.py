"""Reuse completed full-FEM time studies to qualify finer ROM steps.

Displacement accuracy is checked only at 20 saved physical times. Full Python
traces independently verify the Unity implementation at 240/480/960 Hz.
No candidate changes a published model or claims continuum convergence.
"""
import base64,hashlib,json
from pathlib import Path
import numpy as np
from .project import OUT,SOURCE
from .extended_reference_run import EXT
from .full_time_convergence import ensure_matching_conditions
from .nonlinear_reduced import step
from .patient_reduced import pressure_protocol


def relative_mass_error(delta,reference,mass):
    weights=np.asarray(mass)[None,:,None]
    return float(np.sqrt(np.sum(weights*delta*delta)/np.sum(weights*reference*reference)))


def main():
    fixtures=[];cases=[]
    for patient in (15,52):
        tag=f'patient_{patient:02d}';bases=[EXT/f'{tag}_cycles5_dt240_level0_gpu_gpu_amg',
            *[EXT/f'{tag}_cycles1_dt{hz}_level0_gpu_gpu_amg' for hz in (480,960)]]
        reports=[json.loads(p.with_suffix('.json').read_text(encoding='utf-8')) for p in bases]
        data=[np.load(str(p)+'_fields.npz') for p in bases]
        try:
            ensure_matching_conditions(data,reports)
            times=data[-1]['times'];reference=data[-1]['displacements'];mass=data[-1]['mass']
        finally:
            for archive in data:archive.close()
        model_path=OUT/f'{tag}_nonlinear_enriched_model.npz'
        model_sha=hashlib.sha256(model_path.read_bytes()).hexdigest()
        if any(r['model_sha256']!=model_sha for r in reports):raise RuntimeError('Time-quality model differs from full-FEM evidence')
        with np.load(model_path) as archive:
            shapes=archive['shapes'];model={k:archive[k] for k in ('k','cubic','quartic','f0','f1','f2')}
        binary=SOURCE/'Models'/f'PatientNonlinear_{patient:02d}.bytes';binary_sha=hashlib.sha256(binary.read_bytes()).hexdigest()
        for hz in (240,480,960):
            dt=1/hz;q=np.zeros(shapes.shape[1]);v=q.copy();trace=[];predictions=[];indices={round(float(t)*hz) for t in times}
            for index in range(1,hz+1):
                scale=pressure_protocol((index%hz)*dt,'filtered_release');q,v,_=step(q,v,scale,model,dt,reports[0]['rate_per_second']);trace.append(q.copy())
                if index in indices:predictions.append((shapes@q).reshape(-1,3))
            predicted=np.asarray(predictions);delta=predicted-reference
            error=relative_mass_error(delta,reference,mass)
            cases.append({'patient_id':patient,'frequency_hz':hz,'sample_count':len(times),
                'sampled_displacement_mass_L2_vs_960Hz_full_FEM':error,'maximum_sampled_nodal_error_mm':float(np.linalg.norm(delta,axis=2).max()*1000),
                'same_finest_reference_for_all_candidates':True,'all_time_steps_compared_to_FEM':False,'sampled_error_below_1pct':error<=.01,
                'model_sha256':model_sha,'binary_sha256':binary_sha})
            fixtures.append({'patient_id':patient,'frequency_hz':hz,'steps':hz,'dt_seconds':dt,'rank':len(q),
                'binary_sha256':binary_sha,'trace_f64_base64':base64.b64encode(np.asarray(trace,dtype='<f8').tobytes()).decode('ascii')})
    output={'state':'complete','cases':cases,'default_runtime_changed':False,'clinical_validation':False,
        'comparison':'one second, common 20 samples, mass-weighted displacement norm, same 960-Hz full-FEM reference',
        'implementation_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    (EXT/'temporal_quality_candidates.json').write_text(json.dumps(output,indent=2),encoding='utf-8')
    (SOURCE/'Models'/'TemporalQualityFixture.json').write_text(json.dumps({'cases':fixtures}),encoding='utf-8')
    print(json.dumps(output),flush=True)


if __name__=='__main__':main()
