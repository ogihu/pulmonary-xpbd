"""Read-only stage instrumentation; numerical functions and signatures stay intact."""
import os
import sys
import time
from contextlib import contextmanager


class InitializationObserver:
    def __init__(self, emit, sample=None):
        if sample is None:
            from .bounded_process import memory_sample
            sample = lambda: memory_sample(os.getpid())
        self.emit = emit
        self.sample = sample
        self.active = []
        self.functions = {}
        self.frames = {}
        self.started = time.perf_counter()

    def record(self, stage, event, started=None, before=None, **extra):
        memory = self.sample()
        value = dict(initialization_stage=stage, initialization_event=event,
                     initialization_elapsed_seconds=time.perf_counter()-self.started,
                     initialization_active_stages=list(self.active), memory=memory,
                     stage_seconds=None, stage_memory_delta_bytes=None,
                     exception_observed=None, initialization_error=None)
        value.update(extra)
        if started is not None:
            value['stage_seconds'] = time.perf_counter()-started
            value['stage_memory_delta_bytes'] = {
                key: memory[key]-before[key] for key in ('working_bytes', 'private_bytes')
                if key in memory and key in before}
        self.emit(value)
        return memory

    @contextmanager
    def stage(self, name):
        self.active.append(name)
        started = time.perf_counter()
        before = self.record(name, 'begin')
        try:
            yield
        except BaseException as exc:
            self.record(name, 'failed', started, before, initialization_error=type(exc).__name__)
            raise
        else:
            self.record(name, 'complete', started, before)
        finally:
            self.active.pop()

    def register(self, name, function):
        self.functions[function.__code__] = name

    def trace(self, frame, event, arg):
        if event == 'call':
            name = self.functions.get(frame.f_code)
            if name is None:
                return None
            self.active.append(name)
            started = time.perf_counter()
            before = self.record(name, 'begin')
            self.frames[id(frame)] = [name, started, before, False]
            return self.trace
        state = self.frames.get(id(frame))
        if state is None:
            return None
        if event == 'exception':
            state[3] = True
        if event == 'return':
            name, started, before, exception = self.frames.pop(id(frame))
            # A constructor can legitimately catch an exception. Only a missing
            # normal return in a non-constructor is ambiguous; never infer pass.
            self.record(name, 'returned', started, before, exception_observed=exception)
            self.active.pop()
        return self.trace

    def __enter__(self):
        self.previous = sys.gettrace()
        if self.previous is not None:
            raise RuntimeError('Initialization observation requires an unused trace hook')
        sys.settrace(self.trace)
        return self

    def __exit__(self, *args):
        sys.settrace(self.previous)


def reference_initialization_observer(emit):
    import pyamg
    from .p2_fem import QuadraticStVK
    from .p2_elements import quadratic_mesh
    from .low_memory_preconditioner import build
    from .p2_dynamic import CachedConsistentMass
    from .p2_gpu_tangent import GPUQuadraticTangent
    from .p2_chunked_state import ChunkedQuadraticStVK
    from .p2_streamed_gpu import StreamedTangent
    observer = InitializationObserver(emit)
    for name, function in (
        ('quadratic_geometry_and_material_buffers', QuadraticStVK.__init__),
        ('quadratic_mesh_expansion', quadratic_mesh),
        ('P1_auxiliary_matrix', build),
        ('PyAMG_smoothed_aggregation', pyamg.smoothed_aggregation_solver),
        ('runtime_buffer_allocation', QuadraticStVK.allocate_runtime_buffers),
        ('consistent_mass_cache', CachedConsistentMass.__init__),
        ('GPU_tangent_initialization', GPUQuadraticTangent.__init__),
        ('GPU_tangent_allocation', GPUQuadraticTangent._allocate),
        ('chunked_material_runtime_buffers', ChunkedQuadraticStVK.allocate_runtime_buffers),
        ('streamed_GPU_allocation', StreamedTangent.__init__),
    ):
        observer.register(name, function)
    return observer
