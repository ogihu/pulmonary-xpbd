"""Single explicit offline-backend factory; Unity deployment is separate."""
import hashlib
import os
from pathlib import Path
from .p2_dynamic import QuadraticDynamic


def mode():
    value=os.environ.get('PULSE_P2_BACKEND','standard')
    if value not in ('standard','streamed'):
        raise ValueError('PULSE_P2_BACKEND must be standard or streamed')
    return value


def source_digest():
    from .p2_streamed_gpu import digest as streamed_digest
    from .p2_gpu_qualification import digest as standard_digest
    return hashlib.sha256((Path(__file__).read_text(encoding='utf-8')+
        streamed_digest()+standard_digest()+mode()).encode()).hexdigest()


class StreamedReference(QuadraticDynamic):
    def __init__(self,*args,**kwargs):
        from .p2_p_multigrid import dynamic_reference
        from .p2_streamed_gpu import attach,digest
        from .p2_spatial_campaign import NEW
        import json
        record=json.loads((NEW/'P2_streamed_GPU_qualification.json').read_text(encoding='utf-8'))
        if not record.get('passed') or record.get('implementation_sha256')!=digest():
            raise RuntimeError('Current streamed-GPU qualification is required before initialization')
        built=dynamic_reference(*args,**kwargs);self.__dict__.update(built.__dict__)
        self.accelerator=None;self.cpu_tangent=self.backend.tangent
        try:self.accelerator=attach(self)
        except BaseException:self.close();raise
        self.backend_selection_reason='explicit_streamed_backend; qualified_P2_operator_and_auxiliary_space'
    def close(self):
        if self.accelerator is not None:
            self.backend.tangent=self.cpu_tangent;self.accelerator.close();self.accelerator=None
    def __del__(self):
        try:self.close()
        except Exception:pass


def make_reference(*args,**kwargs):
    if mode()=='streamed':return StreamedReference(*args,**kwargs)
    from .p2_solver_backend import QualifiedQuadraticDynamic
    return QualifiedQuadraticDynamic(*args,**kwargs)
