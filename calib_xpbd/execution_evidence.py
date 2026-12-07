"""Versioned execution evidence. Collected outside measured solver calls."""
import sys, os, platform, hashlib, subprocess
from pathlib import Path
from datetime import datetime, timezone
import importlib.metadata as md

def environment_record():
    root=Path(__file__).resolve().parents[1]
    # Staged modules still refer to the actual imported numerical packages.
    import calib_xpbd.gpu as gpu
    import src.gpu_cuda_runtime as runtime
    import src.fast_fem_kernels as kernels
    deps={}
    for module in (gpu,runtime,kernels):
        p=Path(module.__file__)
        deps[str(p)]=hashlib.sha256(p.read_bytes()).hexdigest()
    packages={}
    for name in ('numpy','scipy','numba','llvmlite'):
        try:packages[name]=md.version(name)
        except md.PackageNotFoundError:packages[name]=None
    nvrtc=list((Path(runtime.__file__).parents[1]/'.gpu_nvrtc').glob('*.dist-info/METADATA'))
    compiler=[{'file':str(p),'sha256':hashlib.sha256(p.read_bytes()).hexdigest(),'version':next((x[9:] for x in p.read_text(encoding='utf8').splitlines() if x.startswith('Version: ')),None)} for p in nvrtc]
    try:
        p=subprocess.run(['nvidia-smi','--query-gpu=name,driver_version,memory.total','--format=csv,noheader'],capture_output=True,text=True,timeout=10,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        device={'returncode':p.returncode,'output':p.stdout.strip(),'error':p.stderr.strip()}
    except Exception as e:device={'unavailable':type(e).__name__}
    return {'schema':1,'captured_utc':datetime.now(timezone.utc).isoformat(),'python':sys.version,'executable':sys.executable,'platform':platform.platform(),'packages':packages,'nvrtc':compiler,'gpu':device,'dependency_sha256':deps,'thread_environment':{k:os.environ.get(k) for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS')},'scope':'Current run evidence; no claim about historical versions'}
