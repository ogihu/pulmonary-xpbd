"""Five continuous control-tube CPU/GPU P2 cycles; no ROM/patient accuracy claim."""
import json,time
import numpy as np
from .p2_dynamic import QuadraticDynamic
from .p2_gpu_tangent import GPUQuadraticTangent
from .p2_gpu_qualification import digest
from .p2_spatial_campaign import NEW
from .balanced_tube_mesh import mesh
from .patient_reduced import pressure_protocol
from .vtk_loader import MMHG_TO_PA


def run():
    NEW.mkdir(exist_ok=True);path=NEW/'P2_GPU_five_cycle_qualification.json';signature=digest()
    result={'state':'running','passed':False,'implementation_sha256':signature,
        'geometry':'control_eight_sided_tube','mesh_parameters':[2,1,4],
        'dt_seconds':1/240,'cycles_required':5,'completed_steps':0,
        'all_time_steps_compared':False,'patient_spatial_convergence_established':False,
        'ROM_used':False,'full_FEM_speedup_claimed':False,'threshold':1e-7}
    def save():
        temporary=path.with_suffix('.tmp');temporary.write_text(json.dumps(result,indent=2),encoding='utf-8');temporary.replace(path)
    save();cpu=QuadraticDynamic(*mesh(2,1,4));accelerated=QuadraticDynamic(*mesh(2,1,4))
    gpu=GPUQuadraticTangent(accelerated.backend);accelerated.backend.tangent=gpu
    total_error=total_reference=maximum_error=maximum_reference=0.;minimum=1.;cycles=[]
    cycle_error=cycle_reference=0.;started=time.perf_counter()
    try:
        for index in range(1,1201):
            cycle=(index-1)//240;amplitude=(10.,10.,3.5,8.75,5.)[cycle]
            pressure=amplitude*MMHG_TO_PA*pressure_protocol((index%240)/240,'filtered_release')
            cpu_record=cpu.advance(pressure);gpu_record=accelerated.advance(pressure)
            delta=cpu.displacement()-accelerated.displacement();field=cpu.displacement()
            error=float(np.sum(delta*cpu.backend.mass_action(delta,density=1.)))
            reference=float(np.sum(field*cpu.backend.mass_action(field,density=1.)))
            total_error+=error;total_reference+=reference;cycle_error+=error;cycle_reference+=reference
            maximum_error=max(maximum_error,error);maximum_reference=max(maximum_reference,reference)
            minimum=min(minimum,cpu_record['minimum_quadrature_jacobian'],gpu_record['minimum_quadrature_jacobian'])
            if index%240==0:
                cycles.append({'cycle':cycle+1,'amplitude_mmhg':amplitude,
                    'relative_volume_trajectory_L2':float(np.sqrt(cycle_error/max(cycle_reference,1e-30)))})
                cycle_error=cycle_reference=0.
            if index%24==0:
                result.update(completed_steps=index,completed_cycles=index//240,cycles=cycles,
                    relative_volume_trajectory_L2=float(np.sqrt(total_error/max(total_reference,1e-30))),
                    peak_volume_error_ratio=float(np.sqrt(maximum_error/max(maximum_reference,1e-30))),
                    minimum_quadrature_jacobian=minimum,elapsed_seconds=time.perf_counter()-started)
                save();print(json.dumps({'GPU_cycle_steps':index,'cycles':index//240,'error':result['relative_volume_trajectory_L2']}),flush=True)
        if digest()!=signature:raise RuntimeError('GPU cycle implementation changed during qualification')
        result.update(state='complete',all_time_steps_compared=True,
            passed=bool(result['relative_volume_trajectory_L2']<=1e-7 and result['peak_volume_error_ratio']<=1e-7
                and minimum>0 and len(cycles)==5 and all(r['relative_volume_trajectory_L2']<=1e-7 for r in cycles)))
        save();return result
    finally:gpu.close()


if __name__=='__main__':
    try:print(json.dumps(run()),flush=True)
    except Exception as exc:
        path=NEW/'P2_GPU_five_cycle_qualification.json';result=json.loads(path.read_text(encoding='utf-8')) if path.exists() else {}
        result.update(state='failed',passed=False,error=str(exc));path.write_text(json.dumps(result,indent=2),encoding='utf-8');raise
