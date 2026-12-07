"""Select the qualified offline tangent accelerator; never changes Unity physics."""
import json,os
import numpy as np
from .p2_dynamic import QuadraticDynamic
from .p2_gpu_tangent import GPUQuadraticTangent
from .p2_gpu_qualification import digest as qualification_digest
from .p2_spatial_campaign import NEW


def qualification_current(record,signature):
    cpu=record.get('cpu_tangent_seconds',[]);gpu=record.get('gpu_state_update_and_tangent_seconds',[])
    dynamic=record.get('dynamic_checks',[]);errors=record.get('tangent_relative_L2_errors',[])
    finite=record.get('finite_difference_force_relative_L2_errors',[])
    return bool(record.get('state')=='complete' and record.get('passed') is True
        and record.get('implementation_sha256')==signature and len(cpu)>=4 and len(gpu)==len(cpu)
        and np.isfinite(cpu).all() and np.isfinite(gpu).all() and min(gpu)>0
        and np.median(cpu)>1.2*np.median(gpu) and len(errors)>=4
        and np.isfinite(errors).all() and max(errors)<=1e-10
        and len(finite)>=4 and np.isfinite(finite).all() and max(finite)<=1e-5
        and {r.get('rate_hz') for r in dynamic}=={240,480,960}
        and all(r.get('passed') is True and len(r.get('relative_displacement_errors',[]))>=4
            and np.isfinite(r['relative_displacement_errors']).all()
            and max(r['relative_displacement_errors'])<=1e-7 for r in dynamic))


def cycle_qualification_current(record,signature):
    errors=[record.get('relative_volume_trajectory_L2',float('inf')),record.get('peak_volume_error_ratio',float('inf'))]
    cycles=record.get('cycles',[])
    return bool(record.get('state')=='complete' and record.get('passed') is True
        and record.get('implementation_sha256')==signature and record.get('completed_steps')==1200
        and record.get('completed_cycles')==5 and record.get('all_time_steps_compared') is True
        and np.isfinite(errors).all() and min(errors)>=0 and max(errors)<=1e-7
        and record.get('minimum_quadrature_jacobian',0)>0 and len(cycles)==5
        and all(np.isfinite(r.get('relative_volume_trajectory_L2',float('inf')))
            and 0<=r['relative_volume_trajectory_L2']<=1e-7 for r in cycles))


class QualifiedQuadraticDynamic(QuadraticDynamic):
    def __init__(self,*args,**kwargs):
        self.accelerator=None;self.solver_backend='CPU_P2';self.backend_selection_reason='no_current_qualified_GPU_receipt'
        super().__init__(*args,**kwargs)
        if os.environ.get('PULSE_P2_GPU','').lower()=='off':
            self.backend_selection_reason='CPU_forced_for_independent_validation';return
        try:record=json.loads((NEW/'P2_GPU_qualification.json').read_text(encoding='utf-8'))
        except (OSError,ValueError):return
        if not qualification_current(record,qualification_digest()):return
        try:cycles=json.loads((NEW/'P2_GPU_five_cycle_qualification.json').read_text(encoding='utf-8'))
        except (OSError,ValueError):
            self.backend_selection_reason='waiting_for_five_cycle_CPU_GPU_qualification';return
        if not cycle_qualification_current(cycles,qualification_digest()):
            self.backend_selection_reason='waiting_for_current_five_cycle_CPU_GPU_qualification';return
        try:
            self.accelerator=GPUQuadraticTangent(self.backend)
        except (OSError,RuntimeError) as exc:
            self.backend_selection_reason='GPU_initialization_failed_CPU_preserved: '+str(exc);return
        self.cpu_tangent=self.backend.tangent;self.backend.tangent=self.accelerator
        self.solver_backend='FP64_GPU_P2_tangent_CPU_residual_and_GMRES'
        self.backend_selection_reason='current_CPU_GPU_operator_and_dynamic_checks_passed; transfer_inclusive_microbenchmark_improved'
    def close(self):
        if self.accelerator is not None:
            self.backend.tangent=self.cpu_tangent;self.accelerator.close();self.accelerator=None
    def __del__(self):
        try:self.close()
        except Exception:pass  # CUDA may already be destroyed at interpreter shutdown.
