"""Validate the implementation that produced an extended FEM receipt."""
import hashlib
from pathlib import Path


def reference_current(report):
    if not report.get('implementation_sha256'):
        return not report.get('gpu_implementation_sha256')
    from .fast_fem_solver import engine_digest
    source=Path(__file__).resolve().parent
    if report['implementation_sha256']!=engine_digest():return False
    expected=report.get('experiment_sha256')
    if expected and expected!=hashlib.sha256((source/'extended_reference_run.py').read_bytes()).hexdigest():return False
    expected=report.get('gpu_implementation_sha256')
    if expected:
        files=('gpu_cuda_runtime.py','gpu_fem_backend.py','gpu_resident_cg.py','gpu_amg.py')
        if expected!=hashlib.sha256(b''.join((source/f).read_bytes() for f in files)).hexdigest():return False
    return True
