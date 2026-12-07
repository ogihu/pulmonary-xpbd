"""Compatibility checks for saved results. No inferred replacement for missing evidence."""
import hashlib


def file_sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def require_compatible(left, right):
    # Same-patient comparisons only. Cross-patient transfer is checked separately.
    required = ('mesh', 'frames', 'dtype', 'reference', 'reference_sha256',
                'contract_digest', 'criteria_digest', 'hold_from_frame')
    for field in required:
        if field not in left or field not in right or left[field] is None or right[field] is None:
            raise ValueError('Missing comparison evidence: ' + field)
        if left[field] != right[field]:
            raise ValueError('Incompatible comparison evidence: ' + field)
    # Legacy calibration headers omit these fields: identity is then supported by
    # the required reference hashes and contract, not by invented defaults.
    for field in ('young_kpa', 'pressure_mmhg', 'ramp_s'):
        if field in left and field in right and left[field] != right[field]:
            raise ValueError('Incompatible physical condition: ' + field)
