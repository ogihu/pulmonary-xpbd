"""OS-owned exclusive campaign lock; process exit releases a stale lock."""
from contextlib import contextmanager
import os
import time


@contextmanager
def exclusive_campaign(path):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('a+b') as handle:
        if handle.seek(0,2)==0:handle.write(b'0');handle.flush()
        handle.seek(0)
        try:
            if os.name=='nt':
                import msvcrt
                msvcrt.locking(handle.fileno(),msvcrt.LK_NBLCK,1)
            else:
                import fcntl
                fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except OSError as exc:
            raise RuntimeError('Extended verification is already running; use project status to inspect progress') from exc
        try:yield
        finally:
            handle.seek(0)
            if os.name=='nt':msvcrt.locking(handle.fileno(),msvcrt.LK_UNLCK,1)
            else:fcntl.flock(handle,fcntl.LOCK_UN)


@contextmanager
def wait_for_exclusive(path,timeout_seconds=3600):
    """Serialize manual validation and final performance qualification."""
    deadline=time.monotonic()+timeout_seconds
    while True:
        manager=exclusive_campaign(path)
        try:
            manager.__enter__();break
        except RuntimeError as exc:
            if 'already running' not in str(exc):raise
            if time.monotonic()>=deadline:raise TimeoutError('Validation workload is still active') from exc
            time.sleep(.1)
    try:yield
    finally:manager.__exit__(None,None,None)
