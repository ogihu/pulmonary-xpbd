"""Error metrics. Magnitude and shape are reported separately, never summed.

With the mass inner product <a,b> = sum_n m_n a_n.b_n over free nodes and
u = a*ref + r, <r, ref> = 0:
    total^2 = (a - 1)^2 + shape^2       (exact Pythagorean split, both reported)
`best_scale_error` instead rescales the XPBD field (s* u) as in the earlier transfer audit.
"""
from __future__ import annotations

import numpy as np

from .mesh import CalibMesh, signed_volumes


def _inner(a, b, weights):
    return float(np.sum(weights[:, None] * a * b))


def error_decomposition(u, reference, mesh: CalibMesh, mass) -> dict:
    u = np.asarray(u, dtype=float).reshape(-1, 3)
    ref = np.asarray(reference, dtype=float).reshape(-1, 3)
    weights = np.where(mesh.fixed, 0., np.asarray(mass, dtype=float))
    rr = _inner(ref, ref, weights)
    if rr <= 0:
        raise ValueError('Reference field is zero')
    norm = np.sqrt(rr)
    a = _inner(u, ref, weights) / rr
    shape_field = u - a * ref
    uu = _inner(u, u, weights)
    s = _inner(u, ref, weights) / uu if uu > 0 else float('nan')
    rms_ref = np.sqrt(rr / weights.sum())
    return {
        'relative_total': float(np.sqrt(_inner(u - ref, u - ref, weights)) / norm),
        'magnitude_ratio': float(a),
        'relative_magnitude_error': float(abs(a - 1)),
        'relative_shape_error': float(np.sqrt(_inner(shape_field, shape_field, weights)) / norm),
        'best_scale_factor': float(s),
        'best_scale_error': float(np.sqrt(_inner(s * u - ref, s * u - ref, weights)) / norm) if uu > 0 else float('nan'),
        'max_node_error_over_rms_reference': float(np.linalg.norm(u - ref, axis=1).max() / rms_ref),
        'shape_error_field': np.linalg.norm(shape_field, axis=1) / rms_ref,
    }


def jacobians(mesh: CalibMesh, u) -> np.ndarray:
    return signed_volumes(mesh.rest + np.asarray(u).reshape(-1, 3), mesh.tets) / mesh.volumes


def pressure_surface_area_ratio(mesh: CalibMesh, u) -> float:
    def area(points):
        a, b, c = (points[mesh.faces[:, i]] for i in range(3))
        return float(0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1).sum())
    return area(mesh.rest + np.asarray(u).reshape(-1, 3)) / area(mesh.rest)


def state_metrics(u, reference, mesh: CalibMesh, mass, fem=None, pressure_pa=None, predictor=None, dt=None) -> dict:
    """Scalar summary; the per-node shape field is returned separately for structure analysis."""
    result = error_decomposition(u, reference, mesh, mass)
    field = result.pop('shape_error_field')
    j = jacobians(mesh, u)
    result.update(minimum_jacobian=float(j.min()), inverted_tets=int((j <= 0).sum()),
                  pressure_surface_area_ratio=pressure_surface_area_ratio(mesh, u),
                  reference_pressure_surface_area_ratio=pressure_surface_area_ratio(mesh, reference),
                  max_displacement_m=float(np.linalg.norm(np.asarray(u).reshape(-1, 3), axis=1).max()),
                  reference_max_displacement_m=float(np.linalg.norm(np.asarray(reference).reshape(-1, 3), axis=1).max()))
    if fem is not None:
        result['fem_equation_relative_residual'] = fem.residual(u, pressure_pa, predictor, dt)[1]
    return result, field
