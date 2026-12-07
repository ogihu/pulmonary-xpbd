"""Opt-in qualification boundary and provenance for host launch optimization."""
import hashlib
import json
from pathlib import Path
import numpy as np
from .contract import CONTRACT

MODES = ('legacy', 'cached')

def validate_launch(mode, mesh, young, variant, substeps, sweeps, scale,
                    dtype, color_order, status_read_mode, frames, hold_from, load):
    if mode not in MODES:
        raise ValueError('launch_mode must be legacy or cached')
    if mode == 'legacy':
        return
    qualified = (mesh.name in ('patient_09', 'patient_52', 'patient_13', 'patient_51')
                 and variant['name'] == 'standard_block'
                 and variant['projector'] == 'block' and variant['update'] == 'standard'
                 and young == 206 and (substeps, sweeps) in ((64, 8), (128, 4)) and scale == 1
                 and dtype == 'float32' and color_order == 'fixed_start'
                 and status_read_mode == 'sweep' and frames == 48 and hold_from == 24
                 and CONTRACT.digest() == '3506242f726fbb873c654b4c2f9f4b554ba7e7673741eecf837227b1c5a71000')
    if not qualified:
        raise ValueError('cached launch is qualified only for patients 9/52/13/51, standard_block, '
                         'E206, fixed_start, (n64 k8 or n128 k4), c1 FP32, sweep checks, 48 frames and 0.1s ramp')
    from .trajectory import ramp_hold
    expected = ramp_hold(CONTRACT.pressure_pa(10), .1)
    times = [f * CONTRACT.frame_dt_s + (s + 1) * CONTRACT.frame_dt_s / substeps
             for f in range(48) for s in range(substeps)]
    actual = np.asarray([load(t) for t in times])
    if not np.array_equal(actual, np.asarray([expected(t) for t in times])):
        raise ValueError('cached launch requires the qualified 10 mmHg / 0.1s ramp load history')

def launch_record(mode, status_read_mode):
    here = Path(__file__).resolve().parent
    paths = [here/'gpu.py', here/'gpu_launch_policy.py', here/'run_gpu_trajectory.py',
             here/'xpbd_stvk.py', here/'contract.py', here.parent/'src/gpu_cuda_runtime.py']
    if mode == 'cached':
        paths.append(here/'gpu_cached_launch.py')
    if status_read_mode == 'substep':
        paths.append(here/'gpu_status_batch.py')
    files = {p.relative_to(here.parent).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
             for p in paths}
    combined = hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()
    return dict(launch_mode=mode, status_read_mode=status_read_mode,
                implementation_sha256=combined, files=files,
                scope=('per-instance host argument cache; unchanged kernels and safety cadence'
                       if mode == 'cached' else 'legacy host argument construction'),
                thread_contract='one caller per GPU instance; shared-instance concurrency unqualified')
