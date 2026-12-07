from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import vtk
from vtk.util.numpy_support import numpy_to_vtk, vtk_to_numpy

from .project_paths import FEM_VTK_FOLDER, REFERENCE_COORDINATE_FILE

MM_TO_M = 1.0e-3
MMHG_TO_PA = 133.322368

FIXED_ARRAYS = ("LPA:ZERO_ENDS", "RPA:ZERO_ENDS", "RVOT:ZERO_ENDS")
INNER_ARRAY = "PSHELL_:ZERO_INTERNAL:PRESION"


@dataclass
class XPBDMesh:
    patient_id: int
    rest_points_m: np.ndarray
    wedges: np.ndarray
    tets: np.ndarray
    edges: np.ndarray
    edge_effective_volume_m3: np.ndarray
    tet_rest_volumes_m3: np.ndarray
    dm_inverse: np.ndarray
    minimum_altitude_m: np.ndarray
    node_volumes_m3: np.ndarray
    fixed_mask: np.ndarray
    inner_mask: np.ndarray
    pressure_triangles: np.ndarray
    source_vtk: Path
    end_centres_m: np.ndarray | None = None


def result_path(root: Path, patient_id: int, modulus_kpa: int, pressure_mmhg: int) -> Path:
    return (
        root
        / FEM_VTK_FOLDER
        / f"강성_{modulus_kpa}kPa"
        / f"압력_{pressure_mmhg}mmHg"
        / f"PATIENT_{patient_id:02d}_MODULUS_{modulus_kpa}_PRESSURE_{pressure_mmhg}.vtk"
    )


def read_unstructured_grid(path: Path) -> vtk.vtkUnstructuredGrid:
    reader = vtk.vtkUnstructuredGridReader()
    reader.SetFileName(str(path))
    reader.Update()
    grid = reader.GetOutput()
    if grid.GetNumberOfPoints() == 0:
        raise ValueError(f"VTK를 읽지 못했습니다: {path}")
    if not isinstance(grid, vtk.vtkUnstructuredGrid):
        raise TypeError(f"UNSTRUCTURED_GRID가 아닙니다: {path}")
    return grid


def grid_points_m(grid: vtk.vtkUnstructuredGrid) -> np.ndarray:
    return np.asarray(vtk_to_numpy(grid.GetPoints().GetData()), dtype=np.float64) * MM_TO_M


def load_reference_points(reference_txt: Path, patient_id: int) -> np.ndarray:
    if patient_id < 1:
        raise ValueError("patient_id는 1 이상이어야 합니다.")
    with reference_txt.open("r", encoding="utf-8") as handle:
        line = ""
        for _ in range(patient_id):
            line = handle.readline()
            if not line:
                raise IndexError(f"기준 좌표에 Patient {patient_id:02d} 행이 없습니다.")
    values = np.fromstring(line, sep=" ", dtype=np.float64)
    if values.size % 3:
        raise ValueError(f"Patient {patient_id:02d} 기준 좌표 수가 3의 배수가 아닙니다.")
    return values.reshape((-1, 3)) * MM_TO_M


def _point_array(grid: vtk.vtkUnstructuredGrid, name: str) -> np.ndarray:
    array = grid.GetPointData().GetArray(name)
    if array is None:
        raise KeyError(f"VTK point-data 배열이 없습니다: {name}")
    return np.asarray(vtk_to_numpy(array))


def _extract_wedges(grid: vtk.vtkUnstructuredGrid) -> np.ndarray:
    wedges: list[list[int]] = []
    for index in range(grid.GetNumberOfCells()):
        cell = grid.GetCell(index)
        if cell.GetCellType() != vtk.VTK_WEDGE:
            raise ValueError(f"지원하지 않는 셀 타입 {cell.GetCellType()} (index={index})")
        wedges.append([cell.GetPointId(j) for j in range(6)])
    return np.asarray(wedges, dtype=np.int64)


def _tets_from_wedges(wedges: np.ndarray, scheme: str) -> np.ndarray:
    """쐐기 하나당 사면체 세 개. 대각선 선택이 scheme마다 다르다."""
    if scheme not in {"diag_a", "diag_b"}:
        raise ValueError(f"지원하지 않는 쐐기 분할입니다: {scheme}")
    p0, p1, p2, p3, p4, p5 = (wedges[:, i] for i in range(6))
    if scheme == "diag_a":
        groups = ((p0, p1, p2, p5), (p0, p1, p5, p4), (p0, p4, p5, p3))
    else:
        groups = ((p0, p1, p2, p4), (p0, p2, p4, p5), (p0, p3, p4, p5))
    return np.stack([np.stack(group, axis=1) for group in groups], axis=1).reshape((-1, 4))


def _tetrahedralize(grid: vtk.vtkUnstructuredGrid) -> np.ndarray:
    triangle_filter = vtk.vtkDataSetTriangleFilter()
    triangle_filter.SetInputData(grid)
    triangle_filter.TetrahedraOnlyOn()
    triangle_filter.Update()
    tetra_grid = triangle_filter.GetOutput()
    if tetra_grid.GetNumberOfPoints() != grid.GetNumberOfPoints():
        raise ValueError("사면체 변환 중 노드 수가 변경되어 1:1 대응이 깨졌습니다.")
    connectivity = vtk_to_numpy(tetra_grid.GetCells().GetConnectivityArray())
    offsets = vtk_to_numpy(tetra_grid.GetCells().GetOffsetsArray())
    if not np.all(np.diff(offsets) == 4):
        raise ValueError("사면체가 아닌 요소가 변환 결과에 포함되었습니다.")
    return np.asarray(connectivity, dtype=np.int64).reshape((-1, 4))


def _tet_volumes(points: np.ndarray, tets: np.ndarray) -> np.ndarray:
    p0, p1, p2, p3 = (points[tets[:, i]] for i in range(4))
    return np.einsum("ij,ij->i", p1 - p0, np.cross(p2 - p0, p3 - p0)) / 6.0


def _tet_reference_data(
    points: np.ndarray, tets: np.ndarray, volumes: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    p0, p1, p2, p3 = (points[tets[:, i]] for i in range(4))
    dm = np.stack((p1 - p0, p2 - p0, p3 - p0), axis=2)
    dm_inverse = np.linalg.inv(dm)
    face_areas = np.stack(
        (
            0.5 * np.linalg.norm(np.cross(p2 - p1, p3 - p1), axis=1),
            0.5 * np.linalg.norm(np.cross(p3 - p0, p2 - p0), axis=1),
            0.5 * np.linalg.norm(np.cross(p1 - p0, p3 - p0), axis=1),
            0.5 * np.linalg.norm(np.cross(p2 - p0, p1 - p0), axis=1),
        ),
        axis=1,
    )
    altitudes = 3.0 * np.abs(volumes)[:, None] / np.maximum(face_areas, 1.0e-30)
    return dm_inverse, altitudes.min(axis=1)


def _extract_edges(tets: np.ndarray, abs_volumes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    pairs = np.asarray(((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)))
    all_edges = tets[:, pairs].reshape((-1, 2))
    all_edges.sort(axis=1)
    edges, inverse = np.unique(all_edges, axis=0, return_inverse=True)
    effective_volume = np.zeros(len(edges), dtype=np.float64)
    np.add.at(effective_volume, inverse, np.repeat(abs_volumes / 6.0, 6))
    return edges, effective_volume


def _oriented_boundary_faces(points: np.ndarray, tets: np.ndarray) -> np.ndarray:
    faces = np.concatenate(
        (tets[:, [1, 2, 3]], tets[:, [0, 3, 2]], tets[:, [0, 1, 3]], tets[:, [0, 2, 1]]),
        axis=0,
    )
    owners = np.tile(np.arange(len(tets), dtype=np.int64), 4)
    keys = np.sort(faces, axis=1)
    _, first, counts = np.unique(keys, axis=0, return_index=True, return_counts=True)
    boundary_indices = first[counts == 1]
    boundary = faces[boundary_indices].copy()
    owner_centres = points[tets[owners[boundary_indices]]].mean(axis=1)
    face_centres = points[boundary].mean(axis=1)
    normals = np.cross(
        points[boundary[:, 1]] - points[boundary[:, 0]],
        points[boundary[:, 2]] - points[boundary[:, 0]],
    )
    inward = np.einsum("ij,ij->i", normals, face_centres - owner_centres) < 0.0
    boundary[inward, 1], boundary[inward, 2] = (
        boundary[inward, 2].copy(),
        boundary[inward, 1].copy(),
    )
    return boundary


def build_xpbd_mesh(
    root: Path,
    patient_id: int,
    template_modulus: int = 206,
    template_pressure: int = 20,
    tet_scheme: str = "vtk",
) -> XPBDMesh:
    source = result_path(root, patient_id, template_modulus, template_pressure)
    grid = read_unstructured_grid(source)
    rest = load_reference_points(root / REFERENCE_COORDINATE_FILE, patient_id)
    if len(rest) != grid.GetNumberOfPoints():
        raise ValueError(
            f"Patient {patient_id:02d}: 기준 좌표 {len(rest)}개와 VTK 노드 "
            f"{grid.GetNumberOfPoints()}개가 다릅니다."
        )

    wedges = _extract_wedges(grid)
    tets = _tetrahedralize(grid) if tet_scheme == "vtk" else _tets_from_wedges(wedges, tet_scheme)
    signed_volumes = _tet_volumes(rest, tets)
    inverted = signed_volumes < 0.0
    if np.any(inverted):
        tets[inverted, 1], tets[inverted, 2] = (
            tets[inverted, 2].copy(),
            tets[inverted, 1].copy(),
        )
        signed_volumes = _tet_volumes(rest, tets)
    if np.any(np.abs(signed_volumes) < 1.0e-18):
        raise ValueError("부피가 0에 가까운 사면체가 있습니다.")
    dm_inverse, minimum_altitude = _tet_reference_data(rest, tets, signed_volumes)
    edges, edge_volume = _extract_edges(tets, np.abs(signed_volumes))

    node_volumes = np.zeros(len(rest), dtype=np.float64)
    for local in range(4):
        np.add.at(node_volumes, tets[:, local], np.abs(signed_volumes) / 4.0)

    fixed = np.zeros(len(rest), dtype=bool)
    centres=[]
    for name in FIXED_ARRAYS:
        end_mask=_point_array(grid, name).astype(bool)
        if not np.any(end_mask):raise ValueError(f'Empty end boundary: {name}')
        centres.append(rest[end_mask].mean(axis=0))
        fixed |= end_mask
    inner = _point_array(grid, INNER_ARRAY).astype(bool)
    boundary = _oriented_boundary_faces(rest, tets)
    pressure_triangles = boundary[np.all(inner[boundary], axis=1)]
    if not len(pressure_triangles):
        raise ValueError("내부 압력 경계 삼각형을 찾지 못했습니다.")

    return XPBDMesh(
        patient_id=patient_id,
        rest_points_m=rest,
        wedges=wedges,
        tets=tets,
        edges=edges,
        edge_effective_volume_m3=edge_volume,
        tet_rest_volumes_m3=signed_volumes,
        dm_inverse=dm_inverse,
        minimum_altitude_m=minimum_altitude,
        node_volumes_m3=node_volumes,
        fixed_mask=fixed,
        inner_mask=inner,
        pressure_triangles=pressure_triangles,
        source_vtk=source,
        end_centres_m=np.asarray(centres),
    )


def topology_signature(grid: vtk.vtkUnstructuredGrid) -> tuple[int, int, bytes]:
    cells = grid.GetCells()
    connectivity = vtk_to_numpy(cells.GetConnectivityArray())
    return grid.GetNumberOfPoints(), grid.GetNumberOfCells(), connectivity.tobytes()


def write_result_vtk(
    template_path: Path,
    output_path: Path,
    points_m: np.ndarray,
    rest_points_m: np.ndarray,
    fem_points_m: np.ndarray | None = None,
) -> None:
    grid = read_unstructured_grid(template_path)
    if grid.GetNumberOfPoints() != len(points_m):
        raise ValueError("출력 좌표와 VTK 노드 수가 다릅니다.")
    points = vtk.vtkPoints()
    points.SetData(numpy_to_vtk(points_m / MM_TO_M, deep=True))
    grid.SetPoints(points)

    displacement = points_m - rest_points_m
    arrays = [("XPBD_Displacement_m", displacement)]
    if fem_points_m is not None:
        arrays.append(
            ("Error_To_FEM_m", np.linalg.norm(points_m - fem_points_m, axis=1))
        )
    for name, values in arrays:
        array = numpy_to_vtk(values, deep=True)
        array.SetName(name)
        grid.GetPointData().AddArray(array)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    writer = vtk.vtkUnstructuredGridWriter()
    writer.SetFileName(str(output_path))
    writer.SetFileTypeToBinary()
    writer.SetInputData(grid)
    if writer.Write() != 1:
        raise OSError(f"VTK 저장에 실패했습니다: {output_path}")


def iter_condition_paths(
    root: Path,
    patients: Iterable[int],
    moduli: Iterable[int],
    pressures: Iterable[int],
) -> Iterable[tuple[int, int, int, Path]]:
    for patient_id in patients:
        for modulus in moduli:
            for pressure in pressures:
                yield patient_id, modulus, pressure, result_path(root, patient_id, modulus, pressure)
