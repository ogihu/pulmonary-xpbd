"""Fixed representative development diagnostic. Saves states; not a performance benchmark."""
import json
import numpy as np
from . import RESULT_ROOT
from .contract import code_digest
from .gates import VARIANTS
from .run_calibration import Context
from .run_gpu_trajectory import run_config
from .runtime_storage import ProcessLock, atomic_json
from .record_integrity import file_sha256


def main():
    out = RESULT_ROOT / 'followup_residual_20261105'
    out.mkdir(parents=True, exist_ok=True)
    manifest = out / 'diagnostic.json'
    if manifest.exists():
        raise RuntimeError('Existing diagnostic preserved; choose a new version for another run')
    source = RESULT_ROOT / 'calibration/transfer_patient_52_20261104T230612.json'
    old = json.loads(source.read_text(encoding='utf-8'))
    entry = next(e for e in old['configs'] if e['variant']=='standard_block' and e['substeps']==64 and e['sweeps_per_substep']==4)
    c = entry['compliance_scale']
    record = {'protocol':'Post-hoc representative patient52, block n64 k4; c=1, common .9, transferred budget c. Not benchmark.',
              'source_sha256':file_sha256(source), 'code_digest':code_digest(), 'runs':[]}
    atomic_json(manifest,record)
    ctx = Context(52,48,'float32',600.)
    record['header'] = ctx.header('residual_diagnostic')
    variant = next(v for v in VARIANTS if v['name']=='standard_block')
    fem = ctx.reference.fem
    for name,scale in [('baseline',1.),('common',.9),('budget',c)]:
        path = out / (name+'.npz')
        run = run_config(ctx.mesh,ctx.young,variant,64,4,scale,ctx.dtype,ctx.load,48,ctx.reference,
                         ctx.weights,ctx.hold_from,600.,diagnostic_path=path)
        if run['complete']:
            with np.load(path) as data:
                u=data['states'][-1]; pred=data['final_predictor']; dt=float(data['substep_dt'])
            force=fem.external_force(u,ctx.reference.final_pressure).ravel()[fem.free]
            static,_,_=fem.residual(u,ctx.reference.final_pressure)
            inertial=fem._mass_dt(dt)*(u.ravel()[fem.free]-pred.ravel()[fem.free])
            # Uniform compliance multiplier implies uniform inverse energy scaling;
            # report this algebraic diagnostic separately from original-material residual.
            internal=static+force
            norm=max(float(np.linalg.norm(force)),1e-30)
            run['diagnostic']={'force_norm_N':norm,'static_original_over_force':float(np.linalg.norm(static)/norm),
                'dynamic_original_over_force':float(np.linalg.norm(static+inertial)/norm),
                'inertial_over_force':float(np.linalg.norm(inertial)/norm),
                'dynamic_scaled_energy_over_force':float(np.linalg.norm(internal/scale-force+inertial)/norm),
                'denominator':'same free-DOF final external force norm; not the default dynamic solver denominator',
                'state_path':str(path),'state_sha256':file_sha256(path)}
        record['runs'].append(run)
        atomic_json(manifest,record)
        print(name,run['trajectory_class'],run.get('diagnostic'),flush=True)
    record['finished']=True
    atomic_json(manifest,record)


if __name__=='__main__':
    with ProcessLock(RESULT_ROOT/'locks/gpu.lock'):
        main()
