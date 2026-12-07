import hashlib
from pathlib import Path
from src.reference_provenance import reference_current
from src.fast_fem_solver import engine_digest


def test_modified_reference_receipt_rejected():
    source=Path(__file__).resolve().parents[1]/'src'
    gpu=('gpu_cuda_runtime.py','gpu_fem_backend.py','gpu_resident_cg.py','gpu_amg.py')
    report={'implementation_sha256':engine_digest(),
        'experiment_sha256':hashlib.sha256((source/'extended_reference_run.py').read_bytes()).hexdigest(),
        'gpu_implementation_sha256':hashlib.sha256(b''.join((source/p).read_bytes() for p in gpu)).hexdigest()}
    assert reference_current(report)
    for key in report:
        assert not reference_current(dict(report,**{key:'changed'}))


def test_gpu_receipt_requires_reference_engine():
    assert not reference_current({'gpu_implementation_sha256':'unverified'})
