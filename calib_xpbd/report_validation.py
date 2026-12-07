"""Post-run reporting safeguards; not a replacement for the frozen physics gates."""
import math


def run_validity(run, expected_frames=None):
    reasons = []
    frames = run.get('per_frame', [])
    if run.get('complete') is not True:
        reasons.append('incomplete')
    if run.get('trajectory_class') != 'ok':
        reasons.append('trajectory_not_ok')
    count = run.get('frames_completed')
    if not frames or count != len(frames) or (expected_frames is not None and count != expected_frames):
        reasons.append('frame_count_mismatch')
    if [row.get('frame') for row in frames] != list(range(1, len(frames) + 1)):
        reasons.append('frame_order_mismatch')
    for frame in frames:
        shape = frame.get('relative_shape_error')
        if not isinstance(shape, (int, float)) or not math.isfinite(shape) or shape < 0:
            reasons.append('invalid_shape_error')
            break
        j = frame.get('minimum_jacobian')
        if frame.get('status') != 'ok' or not isinstance(j, (int, float)) or not math.isfinite(j) or j <= 0:
            reasons.append('invalid_frame_or_jacobian')
            break
    for name in ('trajectory_rms_error', 'max_relative_error'):
        value = run.get(name)
        if not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
            reasons.append('invalid_' + name)
    return {'valid': not reasons, 'reasons': reasons}


def timing_usable(timing):
    checks = timing.get('run_checks', [])
    values = timing.get('gpu_seconds', [])
    return (len(values) >= 3 and len(checks) == len(values)
            and all(c.get('valid') is True for c in checks)
            and all(isinstance(v, (int, float)) and math.isfinite(v) and v > 0 for v in values)
            and timing.get('concurrent_cpu_jobs') == [])
