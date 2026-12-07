"""Mesh diagnostics recorded as distributions: wall thickness, tetra quality, step numbers.

Definitions (fixed here so tube and patients use the same ones):
  wall thickness h_wall(i)  for every free node i on the pressure (lumen) surface: Euclidean
                            distance to the closest point of the outer surface, where the outer
                            surface is the set of boundary triangles that are neither pressure
                            triangles nor have all three nodes fixed (end caps). Exact
                            point-triangle distance over the `candidates` outer triangles with the
                            nearest centroids (a candidate-set search, not a global search).
  minimum altitude h_alt(e) 3 V_e / (largest face area of e)       -- an element-size measure,
                            NOT the wall thickness.
  mean-ratio quality q(e)   12 (3 V_e)^(2/3) / sum of squared edge lengths (1 = regular tetra).
  dt_sub                    frame_dt / substeps, the step actually used by one XPBD solve.
  pressure number           Pi = p dt_sub^2 / (rho h^2), with h = h_wall (node) or h_alt (element).
  stiffness number          S = E dt_sub^2 / (rho h^2), same h choices.
Pi and S are diagnostic hypotheses taken from the tube scan, not acceptance criteria.
"""
from __future__ import annotations

import numpy as np

from .mesh import CalibMesh

PERCENTILES = (0, 1, 5, 25, 50, 75, 95, 99, 100)
TET_FACES = ((1, 2, 3), (0, 3, 2), (0, 1, 3), (0, 2, 1))


def distribution(values) -> dict:
    values = np.asarray(values, dtype=float).ravel()
    values = values[np.isfinite(values)]
    if values.size == 0:
        return {'count': 0}
    q = np.percentile(values, PERCENTILES)
    return {'count': int(values.size), 'mean': float(values.mean()),
            **{f'p{p}': float(v) for p, v in zip(PERCENTILES, q)}}


def boundary_faces(tets: np.ndarray) -> np.ndarray:
    faces = np.concatenate([tets[:, list(f)] for f in TET_FACES])
    keys = np.sort(faces, axis=1)
    _, index, counts = np.unique(keys, axis=0, return_index=True, return_counts=True)
    return faces[index[counts == 1]]


def outer_faces(mesh: CalibMesh) -> np.ndarray:
    boundary = boundary_faces(mesh.tets)
    pressure = {tuple(sorted(f)) for f in mesh.faces.tolist()}
    keep = [i for i, f in enumerate(boundary.tolist()) if tuple(sorted(f)) not in pressure]
    boundary = boundary[keep]
    return boundary[~mesh.fixed[boundary].all(axis=1)]


def point_triangle_distance(p, a, b, c):
    """Exact distances from points p to triangles (a, b, c); all arrays (n, 3)."""
    ab, ac, ap = b - a, c - a, p - a
    d1, d2 = np.einsum('ij,ij->i', ab, ap), np.einsum('ij,ij->i', ac, ap)
    bp = p - b
    d3, d4 = np.einsum('ij,ij->i', ab, bp), np.einsum('ij,ij->i', ac, bp)
    cp = p - c
    d5, d6 = np.einsum('ij,ij->i', ab, cp), np.einsum('ij,ij->i', ac, cp)
    va, vb, vc = d3 * d6 - d5 * d4, d5 * d2 - d1 * d6, d1 * d4 - d3 * d2
    with np.errstate(divide='ignore', invalid='ignore'):
        denominator = va + vb + vc
        v = vb / denominator
        w = vc / denominator
        closest = a + ab * v[:, None] + ac * w[:, None]
        regions = [
            ((d1 <= 0) & (d2 <= 0), a),
            ((d3 >= 0) & (d4 <= d3), b),
            ((d6 >= 0) & (d5 <= d6), c),
            ((vc <= 0) & (d1 >= 0) & (d3 <= 0), a + ab * (d1 / (d1 - d3))[:, None]),
            ((vb <= 0) & (d2 >= 0) & (d6 <= 0), a + ac * (d2 / (d2 - d6))[:, None]),
            ((va <= 0) & ((d4 - d3) >= 0) & ((d5 - d6) >= 0),
             b + (c - b) * ((d4 - d3) / ((d4 - d3) + (d5 - d6)))[:, None]),
        ]
        chosen = np.zeros(len(p), dtype=bool)
        for mask, point in regions:
            take = mask & ~chosen
            closest[take] = point[take]
            chosen |= take
    return np.linalg.norm(p - closest, axis=1)


def wall_thickness(mesh: CalibMesh, candidates: int = 16) -> tuple[np.ndarray, np.ndarray]:
    """(lumen node ids, thickness in m) per the module definition."""
    from scipy.spatial import cKDTree
    outer = outer_faces(mesh)
    if len(outer) == 0:
        raise ValueError('No outer surface found')
    nodes = np.unique(mesh.faces)
    nodes = nodes[~mesh.fixed[nodes]]
    a, b, c = (mesh.rest[outer[:, i]] for i in range(3))
    k = min(candidates, len(outer))
    _, near = cKDTree((a + b + c) / 3).query(mesh.rest[nodes], k=k)
    near = near.reshape(len(nodes), k)
    p = np.repeat(mesh.rest[nodes], k, axis=0)
    flat = near.ravel()
    distance = point_triangle_distance(p, a[flat], b[flat], c[flat]).reshape(len(nodes), k)
    return nodes, distance.min(axis=1)


def tet_quality(mesh: CalibMesh) -> dict[str, np.ndarray]:
    pts = mesh.rest[mesh.tets]
    volume = mesh.volumes
    areas = np.stack([0.5 * np.linalg.norm(np.cross(pts[:, j] - pts[:, i], pts[:, k] - pts[:, i]), axis=1)
                      for i, j, k in TET_FACES], axis=1)
    edges = np.stack([np.linalg.norm(pts[:, i] - pts[:, j], axis=1)
                      for i, j in ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3))], axis=1)
    return {'minimum_altitude_m': 3 * volume / areas.max(axis=1),
            'mean_ratio_quality': 12 * (3 * volume) ** (2 / 3) / np.sum(edges ** 2, axis=1),
            'shortest_edge_m': edges.min(axis=1), 'longest_edge_m': edges.max(axis=1)}


def step_numbers(h_m, dt_sub, pressure_pa, young_pa, density):
    h2 = np.asarray(h_m, dtype=float) ** 2
    return pressure_pa * dt_sub**2 / (density * h2), young_pa * dt_sub**2 / (density * h2)


def mesh_diagnostics(mesh: CalibMesh, frame_dt: float, substeps, pressure_pa: float, young_pa: float,
                     density: float, candidates: int = 16) -> dict:
    nodes, thickness = wall_thickness(mesh, candidates)
    quality = tet_quality(mesh)
    lumen = np.zeros(len(mesh.rest), dtype=bool)
    lumen[np.unique(mesh.faces)] = True
    wall_elements = lumen[mesh.tets].any(axis=1)
    out = {'definitions': __doc__.split('Definitions')[1].strip(),
           'wall_thickness_m': distribution(thickness), 'wall_thickness_nodes': int(len(nodes)),
           'outer_surface_triangles': int(len(outer_faces(mesh))), 'candidate_triangles': int(candidates),
           'tets': {name: distribution(values) for name, values in quality.items()},
           'lumen_adjacent_tets': {name: distribution(values[wall_elements]) for name, values in quality.items()},
           'steps': []}
    for n in substeps:
        dt_sub = frame_dt / n
        pi_wall, s_wall = step_numbers(thickness, dt_sub, pressure_pa, young_pa, density)
        pi_alt, s_alt = step_numbers(quality['minimum_altitude_m'][wall_elements], dt_sub, pressure_pa, young_pa, density)
        out['steps'].append({'substeps': int(n), 'dt_sub_s': dt_sub, 'frame_dt_s': frame_dt,
                             'pressure_number_wall': distribution(pi_wall),
                             'pressure_number_min_altitude': distribution(pi_alt),
                             'stiffness_number_wall': distribution(s_wall),
                             'stiffness_number_min_altitude': distribution(s_alt)})
    return out
