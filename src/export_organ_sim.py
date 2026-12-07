from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import vtk
import yaml
from vtk.util.numpy_support import numpy_to_vtk, vtk_to_numpy

from .project_paths import dataset_root
from .vtk_loader import (
    MM_TO_M,
    REFERENCE_COORDINATE_FILE,
    _point_array,
    build_xpbd_mesh,
    grid_points_m,
    load_reference_points,
    read_unstructured_grid,
    result_path,
)


def _surface_from_rest(mesh) -> vtk.vtkPolyData:
    grid = read_unstructured_grid(mesh.source_vtk)
    points = vtk.vtkPoints()
    points.SetData(numpy_to_vtk(mesh.rest_points_m / MM_TO_M, deep=True))
    grid.SetPoints(points)

    for name, values in (("Fixed", mesh.fixed_mask), ("Inner", mesh.inner_mask)):
        array = numpy_to_vtk(values.astype(np.uint8), deep=True)
        array.SetName(name)
        grid.GetPointData().AddArray(array)

    surface = vtk.vtkDataSetSurfaceFilter()
    surface.SetInputData(grid)
    surface.PassThroughPointIdsOn()

    triangles = vtk.vtkTriangleFilter()
    triangles.SetInputConnection(surface.GetOutputPort())

    transform = vtk.vtkTransform()
    transform.Scale(MM_TO_M, MM_TO_M, MM_TO_M)
    scaled = vtk.vtkTransformFilter()
    scaled.SetTransform(transform)
    scaled.SetInputConnection(triangles.GetOutputPort())

    normals = vtk.vtkPolyDataNormals()
    normals.SetInputConnection(scaled.GetOutputPort())
    normals.ConsistencyOn()
    normals.AutoOrientNormalsOn()
    normals.SplittingOff()
    normals.Update()
    return normals.GetOutput()


def _obj_vertices_m(path: Path) -> np.ndarray:
    rows = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        if not raw.startswith("v "):
            continue
        parts = raw.split()
        rows.append((float(parts[1]), float(parts[2]), float(parts[3])))
    return np.asarray(rows, dtype=np.float64)


def _match_region_codes(
    surface_m: np.ndarray,
    rest_m: np.ndarray,
    rvot: np.ndarray,
    lpa: np.ndarray,
    rpa: np.ndarray,
) -> tuple[np.ndarray, int]:
    """표면 정점을 기준 체적 노드에 맞춰 1=RVOT, 2=LPA, 3=RPA."""
    lookup: dict[tuple[float, float, float], int] = {}
    quant = np.round(rest_m, 6)
    for index, point in enumerate(quant):
        lookup[(float(point[0]), float(point[1]), float(point[2]))] = index
    codes = np.zeros(len(surface_m), dtype=np.int32)
    missed = 0
    for index, point in enumerate(np.round(surface_m, 6)):
        node = lookup.get((float(point[0]), float(point[1]), float(point[2])))
        if node is None:
            missed += 1
            continue
        if rvot[node]:
            codes[index] = 1
        elif lpa[node]:
            codes[index] = 2
        elif rpa[node]:
            codes[index] = 3
    return codes, missed


def _region_masks(source_vtk: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    grid = read_unstructured_grid(source_vtk)
    return tuple(
        _point_array(grid, name).astype(bool)
        for name in ("RVOT:ZERO_ENDS", "LPA:ZERO_ENDS", "RPA:ZERO_ENDS")
    )


def _flags_or_nearest(poly: vtk.vtkPolyData, name: str, rest: np.ndarray, source: np.ndarray) -> np.ndarray:
    array = poly.GetPointData().GetArray(name)
    if array is not None:
        return np.round(vtk_to_numpy(array)).astype(np.int32)
    surface = np.asarray(vtk_to_numpy(poly.GetPoints().GetData()), dtype=np.float64)
    flags = np.zeros(len(surface), dtype=np.int32)
    for i, point in enumerate(surface):
        flags[i] = int(source[int(np.argmin(np.sum((rest - point) ** 2, axis=1)))])
    return flags


def export_patient(config_path: Path, output: Path, patient_id: int) -> dict:
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    root = dataset_root(config_path, config)
    mesh = build_xpbd_mesh(root, patient_id)
    poly = _surface_from_rest(mesh)

    output.mkdir(parents=True, exist_ok=True)
    obj_path = output / f"Organ_Patient{patient_id:02d}_rest.obj"
    json_path = output / f"Organ_Patient{patient_id:02d}.json"
    writer = vtk.vtkOBJWriter()
    writer.SetFileName(str(obj_path))
    writer.SetInputData(poly)
    if writer.Write() != 1:
        raise OSError(f"OBJ 저장 실패: {obj_path}")

    fixed = _flags_or_nearest(poly, "Fixed", mesh.rest_points_m, mesh.fixed_mask)
    inner = _flags_or_nearest(poly, "Inner", mesh.rest_points_m, mesh.inner_mask)
    payload = {
        "patient_id": patient_id,
        "vertex_count": int(poly.GetNumberOfPoints()),
        "triangle_count": int(poly.GetNumberOfPolys()),
        "fixed_count": int(fixed.sum()),
        "inner_count": int(inner.sum()),
        "coordinate_unit": "metre",
        "note": (
            "rest 표면. LPA/RPA/RVOT 끝은 fixed, 내강 압력면은 inner. "
            "region_codes는 1=RVOT, 2=LPA, 3=RPA. "
            "Unity에서 오브젝트 전체를 밀지 않고 고정점을 핀으로 두고 국소 눌림을 푼다."
        ),
        "fixed_flags": fixed.tolist(),
        "inner_flags": inner.tolist(),
        "region_codes": _surface_region_codes(mesh, poly).tolist(),
    }
    json_path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    summary = {
        "patient_id": patient_id,
        "obj": str(obj_path.resolve()),
        "json": str(json_path.resolve()),
        "vertices": payload["vertex_count"],
        "triangles": payload["triangle_count"],
        "fixed_count": payload["fixed_count"],
        "inner_count": payload["inner_count"],
        "volume_nodes": int(len(mesh.rest_points_m)),
        "volume_fixed": int(mesh.fixed_mask.sum()),
        "volume_inner": int(mesh.inner_mask.sum()),
        "pressure_triangles": int(len(mesh.pressure_triangles)),
    }
    (output / "organ_export_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return summary


def _surface_region_codes(mesh, poly: vtk.vtkPolyData) -> np.ndarray:
    surface = np.asarray(vtk_to_numpy(poly.GetPoints().GetData()), dtype=np.float64)
    rvot, lpa, rpa = _region_masks(mesh.source_vtk)
    codes, missed = _match_region_codes(surface, mesh.rest_points_m, rvot, lpa, rpa)
    if missed:
        raise RuntimeError(f"부위 코드를 맞추지 못한 표면 정점 {missed}개")
    return codes


def attach_region_codes(config_path: Path, patient_id: int, obj_path: Path, json_path: Path) -> dict:
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    root = dataset_root(config_path, config)
    source = result_path(root, patient_id, 206, 20)
    rest = load_reference_points(root / REFERENCE_COORDINATE_FILE, patient_id)
    rvot, lpa, rpa = _region_masks(source)
    if len(rest) != len(rvot):
        raise RuntimeError(f"기준 좌표 {len(rest)}개와 VTK 노드 {len(rvot)}개가 다릅니다.")
    surface = _obj_vertices_m(obj_path)
    codes, missed = _match_region_codes(surface, rest, rvot, lpa, rpa)
    if missed:
        raise RuntimeError(f"부위 코드를 맞추지 못한 표면 정점 {missed}개")
    payload = json.loads(json_path.read_text(encoding="utf-8"))
    payload["region_codes"] = codes.tolist()
    json_path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    counts = {name: int(np.sum(codes == code)) for name, code in (("RVOT", 1), ("LPA", 2), ("RPA", 3))}
    return {"vertices": int(len(surface)), "unmatched": int(missed), **counts}


def _case_metrics(config_path: Path, patient_id: int, modulus_kpa: int, pressure_mmhg: int) -> dict:
    """이미 푼 stage3와 논문에 적힌 면적 쌍만 옮긴다. 없는 환자는 빈 값이다."""
    from .evaluate import PULSE_FEM_CMR_AREA

    metrics: dict = {"single_condition": 1}
    stage3 = (
        config_path.parents[1]
        / "03_분석결과"
        / "02_4.1-4.3_단일예제"
        / f"patient_{patient_id:02d}"
        / f"stage3_PATIENT_{patient_id:02d}_MODULUS_{modulus_kpa}_PRESSURE_{pressure_mmhg}.json"
    )
    if stage3.is_file():
        foundation = json.loads(stage3.read_text(encoding="utf-8")).get("foundation", {})
        metrics["xpbd_rmse"] = float(foundation.get("relative_displacement_rmse", 0.0))
        metrics["xpbd_area_error"] = float(foundation.get("area_relative_error", 0.0))
        metrics["xpbd_cosine"] = float(foundation.get("mean_displacement_cosine", 0.0))
    pair = PULSE_FEM_CMR_AREA.get(patient_id)
    if pair is not None:
        metrics["fem_area_mm2"] = float(pair[0])
        metrics["cmr_area_mm2"] = float(pair[1])
        metrics["fem_cmr_relative"] = float(pair[2])
    if patient_id == 54:
        metrics["comparison_modulus_kpa"] = 268
        metrics["comparison_pressure_mmhg"] = 35
        metrics["cath_systolic_mmhg"] = 34.0
        metrics["cath_mean_mmhg"] = 16.0
    return metrics


def attach_deformed_delta(
    config_path: Path,
    patient_id: int,
    obj_path: Path,
    json_path: Path,
    xpbd_vtk: Path,
    modulus_kpa: int = 206,
    pressure_mmhg: int = 20,
    single_condition: bool = False,
) -> dict:
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    root = dataset_root(config_path, config)
    rest = load_reference_points(root / REFERENCE_COORDINATE_FILE, patient_id)
    deformed = grid_points_m(read_unstructured_grid(xpbd_vtk))
    if len(rest) != len(deformed):
        raise RuntimeError(f"기준 {len(rest)}개와 XPBD {len(deformed)}개가 다릅니다.")
    delta = deformed - rest
    surface = _obj_vertices_m(obj_path)
    lookup: dict[tuple[float, float, float], int] = {}
    for index, point in enumerate(np.round(rest, 6)):
        lookup[(float(point[0]), float(point[1]), float(point[2]))] = index
    surface_delta = np.zeros((len(surface), 3), dtype=np.float64)
    missed = 0
    for index, point in enumerate(np.round(surface, 6)):
        node = lookup.get((float(point[0]), float(point[1]), float(point[2])))
        if node is None:
            missed += 1
            continue
        surface_delta[index] = delta[node]
    if missed:
        raise RuntimeError(f"변형을 맞추지 못한 표면 정점 {missed}개")
    payload = json.loads(json_path.read_text(encoding="utf-8"))
    payload["match_modulus_kpa"] = int(modulus_kpa)
    payload["match_pressure_mmhg"] = int(pressure_mmhg)
    payload["baseline_pressure_mmhg"] = float(config["material"]["baseline_pressure_mmhg"])
    if single_condition:
        payload.update(_case_metrics(config_path, patient_id, modulus_kpa, pressure_mmhg))
        payload["scale_law"] = "(P - baseline) / (match_P - baseline)"
        payload["note"] = (
            "한 환자, 한 조건. 팽창은 검증된 XPBD 변위만 10 mmHg에서 목표 압력까지 비례해 키운다. "
            "다른 강성·압력 칸은 이 메쉬에 다시 풀지 않았다. "
            "fem_cmr_relative는 논문의 PC-CMR 면이고 이 표면의 중간 단면과 다른 면이다."
        )
    else:
        payload["scale_law"] = "(P - baseline) / (match_P - baseline) * (match_E / E)"
        payload["single_condition"] = 0
    payload["deformed_delta"] = surface_delta.reshape(-1).tolist()
    json_path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    rms_mm = float(np.sqrt(np.mean(np.sum(surface_delta**2, axis=1))) * 1.0e3)
    return {
        "vertices": int(len(surface)),
        "unmatched": 0,
        "surface_delta_rms_mm": rms_mm,
        "vtk": str(xpbd_vtk.resolve()),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="수술시뮬용 rest 표면+고정점 내보내기")
    parser.add_argument("--config", type=Path, default=Path("config.yaml"))
    parser.add_argument("--patient", type=int, default=1)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--regions-only", action="store_true")
    parser.add_argument("--deformed-only", action="store_true")
    parser.add_argument(
        "--single-condition",
        action="store_true",
        help="검증된 한 칸만 내보낸다. 강성 배율은 넣지 않는다.",
    )
    parser.add_argument(
        "--xpbd-vtk",
        type=Path,
        default=None,
        help="기준 조건 XPBD VTK. 기본은 03_분석결과 환자 01 206 kPa 20 mmHg",
    )
    args = parser.parse_args()
    config_path = args.config.resolve()
    output = (
        args.output.resolve()
        if args.output is not None
        else config_path.parents[1] / "PulseOrganSim" / "Assets" / "Models"
    )
    obj_path = output / f"Organ_Patient{args.patient:02d}_rest.obj"
    json_path = output / f"Organ_Patient{args.patient:02d}.json"
    if args.regions_only:
        summary = attach_region_codes(config_path, args.patient, obj_path, json_path)
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return
    if args.deformed_only:
        vtk_path = (
            args.xpbd_vtk.resolve()
            if args.xpbd_vtk is not None
            else (
                config_path.parents[1]
                / "03_분석결과"
                / "02_4.1-4.3_단일예제"
                / f"patient_{args.patient:02d}"
                / f"XPBD_PATIENT_{args.patient:02d}_MODULUS_206_PRESSURE_20.vtk"
            )
        )
        summary = attach_deformed_delta(
            config_path,
            args.patient,
            obj_path,
            json_path,
            vtk_path,
            single_condition=args.single_condition,
        )
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return
    summary = export_patient(config_path, output, args.patient)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
