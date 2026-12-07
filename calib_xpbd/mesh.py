"""P1 tetra meshes for the calibration study: patient loader, test tube, element coloring.

Pressure triangles follow the `src.vtk_loader` convention: the normal points out of
the solid (into the lumen), so the pressure force -p/6 (e1 x e2) pushes the wall outward.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from numba import njit

from . import DATA_ROOT


@dataclass
class CalibMesh:
    name: str
    rest: np.ndarray
    tets: np.ndarray
    faces: np.ndarray
    fixed: np.ndarray
    source: str = ''
    _coloring: tuple | None = field(default=None, repr=False)

    def __post_init__(self):
        self.rest = np.ascontiguousarray(self.rest, dtype=np.float64)
        self.tets = np.ascontiguousarray(self.tets, dtype=np.int64)
        self.faces = np.ascontiguousarray(self.faces, dtype=np.int64)
        self.fixed = np.ascontiguousarray(self.fixed, dtype=bool)
        if self.rest.ndim != 2 or self.rest.shape[1] != 3 or not np.isfinite(self.rest).all():
            raise ValueError('Rest coordinates must be finite N by 3')
        if self.tets.ndim != 2 or self.tets.shape[1] != 4 or self.tets.min() < 0 or self.tets.max() >= len(self.rest):
            raise ValueError('Invalid tetra connectivity')
        if self.fixed.shape != (len(self.rest),) or not self.fixed.any():
            raise ValueError('Ends-only boundary needs a nonempty per-node fixed mask')
        if np.any(signed_volumes(self.rest, self.tets) <= 1e-18):
            raise ValueError('Tetra must be positively oriented and nondegenerate')

    @property
    def volumes(self) -> np.ndarray:
        return signed_volumes(self.rest, self.tets)

    def lumped_mass(self, density: float) -> np.ndarray:
        mass = np.zeros(len(self.rest))
        for i in range(4):
            np.add.at(mass, self.tets[:, i], density * self.volumes / 4)
        if np.any(mass <= 0):
            raise ValueError('Unconnected node without mass')
        return mass

    def inverse_mass(self, density: float) -> np.ndarray:
        inverse = 1 / self.lumped_mass(density)
        inverse[self.fixed] = 0
        return inverse

    def coloring(self) -> tuple[np.ndarray, np.ndarray]:
        """Element order grouped by color, and color offsets into that order."""
        if self._coloring is None:
            colors = greedy_colors(self.tets, len(self.rest))
            order = np.argsort(colors, kind='stable').astype(np.int64)
            pointer = np.r_[0, np.cumsum(np.bincount(colors))].astype(np.int64)
            self._coloring = (order, pointer)
        return self._coloring

    def distance_to_fixed(self) -> np.ndarray:
        from scipy.spatial import cKDTree
        return cKDTree(self.rest[self.fixed]).query(self.rest)[0]

    def summary(self) -> dict:
        order, pointer = self.coloring()
        return {'name': self.name, 'nodes': int(len(self.rest)), 'tets': int(len(self.tets)),
                'pressure_triangles': int(len(self.faces)), 'fixed_nodes': int(self.fixed.sum()),
                'colors': int(len(pointer) - 1), 'source': self.source}


def signed_volumes(points: np.ndarray, tets: np.ndarray) -> np.ndarray:
    p0, p1, p2, p3 = (points[tets[:, i]] for i in range(4))
    return np.einsum('ij,ij->i', p1 - p0, np.cross(p2 - p0, p3 - p0)) / 6


@njit(cache=True)
def greedy_colors(tets, node_count):
    used = np.zeros(node_count, dtype=np.int64)
    colors = np.empty(len(tets), dtype=np.int64)
    for e in range(len(tets)):
        mask = used[tets[e, 0]] | used[tets[e, 1]] | used[tets[e, 2]] | used[tets[e, 3]]
        color = 0
        while color < 63 and (mask >> color) & 1:
            color += 1
        if color >= 63:
            raise ValueError('More than 63 element colors')
        colors[e] = color
        bit = np.int64(1) << color
        for k in range(4):
            used[tets[e, k]] |= bit
    return colors


def load_patient(patient_id: int, root: Path = DATA_ROOT) -> CalibMesh:
    from src.vtk_loader import build_xpbd_mesh
    mesh = build_xpbd_mesh(root, int(patient_id))
    return CalibMesh(f'patient_{int(patient_id):02d}', mesh.rest_points_m, mesh.tets,
                     mesh.pressure_triangles, mesh.fixed_mask, str(mesh.source_vtk))


def tube(sectors=16, radial_nodes=2, axial_nodes=5, inner=0.010, thickness=0.0016, length=0.030) -> CalibMesh:
    """Annular tube; both end rings fully fixed, inner surface pressurised."""
    def node(z, r, s):
        return (z * radial_nodes + r) * sectors + (s % sectors)
    radii = np.linspace(inner, inner + thickness, radial_nodes)
    points = np.array([[radius * np.cos(2 * np.pi * s / sectors), radius * np.sin(2 * np.pi * s / sectors), z]
                       for z in np.linspace(-length / 2, length / 2, axial_nodes) for radius in radii
                       for s in range(sectors)])
    split = ((0, 1, 2, 6), (0, 2, 3, 6), (0, 3, 7, 6), (0, 7, 4, 6), (0, 4, 5, 6), (0, 5, 1, 6))
    tets, faces = [], []
    for z in range(axial_nodes - 1):
        for r in range(radial_nodes - 1):
            for s in range(sectors):
                h = [node(z, r, s), node(z, r + 1, s), node(z, r + 1, s + 1), node(z, r, s + 1),
                     node(z + 1, r, s), node(z + 1, r + 1, s), node(z + 1, r + 1, s + 1), node(z + 1, r, s + 1)]
                tets.extend([[h[j] for j in t] for t in split])
                if r == 0:
                    faces.extend([[h[0], h[3], h[7]], [h[0], h[7], h[4]]])
    tets, faces = np.array(tets), np.array(faces)
    flip = signed_volumes(points, tets) < 0
    tets[flip, 1], tets[flip, 2] = tets[flip, 2].copy(), tets[flip, 1].copy()
    a, b, c = (points[faces[:, i]] for i in range(3))
    radial = (a + b + c) / 3
    radial[:, 2] = 0
    outward = np.einsum('ij,ij->i', np.cross(b - a, c - a), radial) > 0
    faces[outward, 1], faces[outward, 2] = faces[outward, 2].copy(), faces[outward, 1].copy()
    fixed = np.isclose(np.abs(points[:, 2]), length / 2)
    return CalibMesh('tube', points, tets, faces, fixed, 'calib_xpbd.mesh.tube')
