"""Run guards: refuse heavy runs while the signed E chain runs; one writer per output directory."""
from __future__ import annotations

import subprocess

PROTECTED_SCRIPTS = ('revalidate_E.py', 'repair_chain.py')


def protected_processes() -> list[str]:
    command = ("Get-CimInstance Win32_Process -Filter \"Name like 'python%'\" | "
               "ForEach-Object { \"$($_.ProcessId) $($_.CommandLine)\" }")
    try:
        result = subprocess.run(['powershell', '-NoProfile', '-Command', command], capture_output=True,
                                text=True, encoding='utf-8', errors='replace', timeout=60)
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise RuntimeError('Cannot verify that the E revalidation has finished') from exc
    if result.returncode != 0 or not result.stdout.strip():
        raise RuntimeError(f'Process query failed (exit {result.returncode}); not treated as idle: '
                           f'{result.stderr.strip()[:300]}')
    return [line.strip() for line in result.stdout.splitlines() if any(name in line for name in PROTECTED_SCRIPTS)]


def pid_alive(pid: int) -> bool:
    import ctypes
    from ctypes import wintypes
    kernel32 = ctypes.WinDLL('kernel32', use_last_error=True)
    kernel32.OpenProcess.restype = wintypes.HANDLE
    kernel32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    handle = kernel32.OpenProcess(0x1000, False, int(pid))  # PROCESS_QUERY_LIMITED_INFORMATION
    if not handle:
        return ctypes.get_last_error() == 5  # access denied: the process exists
    code = wintypes.DWORD()
    try:
        kernel32.GetExitCodeProcess(handle, ctypes.byref(code))
        return code.value == 259  # STILL_ACTIVE
    finally:
        kernel32.CloseHandle(handle)


class OutputLock:
    """One writer per output directory: refuses while the recorded owner process is alive;
    a lock left by a dead process is replaced (and reported)."""

    def __init__(self, directory, label: str):
        import json
        import os
        import uuid
        from .runtime_storage import ProcessLock, atomic_json
        from datetime import datetime, timezone
        self.path = directory / 'running.lock'
        self.stale = None
        try:
            self._lease = ProcessLock(directory / 'writer.lease')
        except RuntimeError as exc:
            raise SystemExit(str(exc)) from exc
        self._token = uuid.uuid4().hex
        try:
            if self.path.exists():
                owner = json.loads(self.path.read_text(encoding='utf-8'))
                if pid_alive(owner['pid']):
                    raise SystemExit(f'{directory.name} already has live owner {owner["pid"]}')
                self.stale = owner
            atomic_json(self.path, {'pid': os.getpid(), 'label': label, 'token': self._token,
                                    'started_utc': datetime.now(timezone.utc).isoformat()})
        except BaseException:
            self._lease.release()
            raise

    def release(self):
        import json
        try:
            if self.path.exists():
                owner = json.loads(self.path.read_text(encoding='utf-8'))
                if owner.get('token') == self._token:
                    self.path.unlink()
        finally:
            self._lease.release()


def memory_bytes() -> dict:
    """Current and peak working set of this process (Windows psapi)."""
    import ctypes
    from ctypes import wintypes

    class Counters(ctypes.Structure):
        _fields_ = [('cb', wintypes.DWORD), ('PageFaultCount', wintypes.DWORD),
                    ('PeakWorkingSetSize', ctypes.c_size_t), ('WorkingSetSize', ctypes.c_size_t),
                    ('QuotaPeakPagedPoolUsage', ctypes.c_size_t), ('QuotaPagedPoolUsage', ctypes.c_size_t),
                    ('QuotaPeakNonPagedPoolUsage', ctypes.c_size_t), ('QuotaNonPagedPoolUsage', ctypes.c_size_t),
                    ('PagefileUsage', ctypes.c_size_t), ('PeakPagefileUsage', ctypes.c_size_t)]
    counters = Counters()
    counters.cb = ctypes.sizeof(Counters)
    kernel32 = ctypes.WinDLL('kernel32', use_last_error=True)
    kernel32.GetCurrentProcess.restype = wintypes.HANDLE
    query = kernel32.K32GetProcessMemoryInfo
    query.argtypes = [wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD]
    query.restype = wintypes.BOOL
    if not query(kernel32.GetCurrentProcess(), ctypes.byref(counters), counters.cb):
        raise OSError(f'GetProcessMemoryInfo failed ({ctypes.get_last_error()})')
    return {'working_set': int(counters.WorkingSetSize), 'peak_working_set': int(counters.PeakWorkingSetSize)}


def require_memory(limit_gb: float, label: str) -> dict:
    usage = memory_bytes()
    if usage['peak_working_set'] > limit_gb * 2**30:
        raise MemoryError(f'{label}: peak working set {usage["peak_working_set"] / 2**30:.2f} GB > {limit_gb} GB')
    return usage


def require_idle(allow_concurrent: bool = False) -> None:
    active = protected_processes()
    if active and not allow_concurrent:
        raise SystemExit('E revalidation still running; heavy calibration runs are blocked:\n  ' + '\n  '.join(active))
