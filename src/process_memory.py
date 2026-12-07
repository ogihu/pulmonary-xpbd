"""Read actual Windows process memory (not the Unity/Mono zero counters)."""
import ctypes as c


class Counters(c.Structure):
    _fields_=[('cb',c.c_uint32),('faults',c.c_uint32)]+[(n,c.c_size_t) for n in ('peak','working','quotaPeakPaged','quotaPaged','quotaPeakNonPaged','quotaNonPaged','pagefile','peakPagefile','private')]


def memory():
    kernel=c.WinDLL('kernel32');kernel.GetCurrentProcess.restype=c.c_void_p;psapi=c.WinDLL('psapi');fn=psapi.GetProcessMemoryInfo;fn.argtypes=[c.c_void_p,c.POINTER(Counters),c.c_uint32]
    value=Counters();value.cb=c.sizeof(value)
    if not fn(kernel.GetCurrentProcess(),c.byref(value),value.cb):raise RuntimeError('Memory counters unavailable')
    return {'peak_working_set_MB':value.peak/1048576,'working_set_MB':value.working/1048576,'private_MB':value.private/1048576}
