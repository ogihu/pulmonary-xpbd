"""Windows-only ownership and resource accounting for a numerical child job."""
import ctypes as c
import os

GIB=1024**3


class Memory(c.Structure):
    _fields_=[('cb',c.c_ulong),('faults',c.c_ulong)]+[(name,c.c_size_t) for name in
        ('peak_working','working','peak_paged','paged','peak_nonpaged','nonpaged','pagefile','peak_pagefile','private')]


class Available(c.Structure):
    _fields_=[('length',c.c_ulong),('load',c.c_ulong)]+[(name,c.c_ulonglong) for name in
        ('total_physical','available_physical','total_pagefile','available_pagefile','total_virtual','available_virtual','extended')]


class BasicLimits(c.Structure):
    _fields_=[('process_time',c.c_longlong),('job_time',c.c_longlong),('flags',c.c_ulong),
        ('minimum_working',c.c_size_t),('maximum_working',c.c_size_t),('active_limit',c.c_ulong),
        ('affinity',c.c_size_t),('priority',c.c_ulong),('scheduling',c.c_ulong)]


class ExtendedLimits(c.Structure):
    _fields_=[('basic',BasicLimits),('io',c.c_ulonglong*6)]+[(name,c.c_size_t) for name in
        ('process_memory','job_memory','peak_process_memory','peak_job_memory')]


class OwnedJob:
    def __init__(self,private_limit):
        if os.name!='nt':raise RuntimeError('This bounded supervisor requires Windows')
        k=self.kernel=c.WinDLL('kernel32',use_last_error=True)
        k.CreateJobObjectW.argtypes=[c.c_void_p,c.c_wchar_p];k.CreateJobObjectW.restype=c.c_void_p
        k.SetInformationJobObject.argtypes=[c.c_void_p,c.c_int,c.c_void_p,c.c_ulong]
        k.OpenProcess.argtypes=[c.c_ulong,c.c_int,c.c_ulong];k.OpenProcess.restype=c.c_void_p
        k.AssignProcessToJobObject.argtypes=[c.c_void_p,c.c_void_p]
        k.IsProcessInJob.argtypes=[c.c_void_p,c.c_void_p,c.POINTER(c.c_int)]
        k.TerminateJobObject.argtypes=[c.c_void_p,c.c_uint]
        k.CloseHandle.argtypes=[c.c_void_p]
        self.handle=k.CreateJobObjectW(None,None)
        if not self.handle:raise c.WinError(c.get_last_error())
        limits=ExtendedLimits();limits.basic.flags=0x2000|0x200;limits.job_memory=private_limit
        if not k.SetInformationJobObject(self.handle,9,c.byref(limits),c.sizeof(limits)):
            error=c.WinError(c.get_last_error());self.close();raise error
    def add(self,pid):
        k=self.kernel;process=k.OpenProcess(0x1000|0x100|0x1,False,pid)
        if not process:raise c.WinError(c.get_last_error())
        try:
            inside=c.c_int()
            if not k.IsProcessInJob(process,self.handle,c.byref(inside)):raise c.WinError(c.get_last_error())
            if not inside.value and not k.AssignProcessToJobObject(self.handle,process):raise c.WinError(c.get_last_error())
        finally:k.CloseHandle(process)
    def stop(self):
        if self.handle and not self.kernel.TerminateJobObject(self.handle,124):raise c.WinError(c.get_last_error())
    def close(self):
        if self.handle:self.kernel.CloseHandle(self.handle);self.handle=None


def memory_sample(pid):
    k=c.WinDLL('kernel32',use_last_error=True)
    k.OpenProcess.argtypes=[c.c_ulong,c.c_int,c.c_ulong];k.OpenProcess.restype=c.c_void_p
    k.CloseHandle.argtypes=[c.c_void_p]
    k.K32GetProcessMemoryInfo.argtypes=[c.c_void_p,c.POINTER(Memory),c.c_ulong]
    k.GlobalMemoryStatusEx.argtypes=[c.POINTER(Available)]
    process=k.OpenProcess(0x1000,False,pid)
    if not process:return {}
    try:
        counters=Memory();counters.cb=c.sizeof(counters)
        if not k.K32GetProcessMemoryInfo(process,c.byref(counters),c.sizeof(counters)):return {}
        available=Available();available.length=c.sizeof(available)
        if not k.GlobalMemoryStatusEx(c.byref(available)):raise c.WinError(c.get_last_error())
        return {'working_bytes':counters.working,'peak_working_bytes':counters.peak_working,
            'private_bytes':counters.private,'peak_commit_bytes':counters.peak_pagefile,
            'system_available_bytes':available.available_physical}
    finally:k.CloseHandle(process)


def budget_reason(sample,elapsed,limit_seconds,private_limit,working_limit,reserve):
    if elapsed>limit_seconds:return 'wall_time_budget'
    if sample.get('private_bytes',0)>private_limit:return 'private_memory_budget'
    if sample.get('working_bytes',0)>working_limit:return 'working_memory_budget'
    if sample and sample.get('system_available_bytes',reserve)>=0 and sample.get('system_available_bytes',reserve)<reserve:
        return 'system_memory_reserve'
    return None
