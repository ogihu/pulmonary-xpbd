from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import vtk
import yaml
from vtk.util.numpy_support import numpy_to_vtk, vtk_to_numpy

from .project_paths import REFERENCE_COORDINATE_FILE, dataset_root, output_folder
from .vtk_loader import grid_points_m, load_reference_points, read_unstructured_grid, result_path

MM_TO_M = 1.0e-3
MODULI = (206, 268, 350, 680, 1640)
PRESSURES = (20, 30, 35)
STAGE3_NAME = re.compile(
    r"stage3_PATIENT_(\d+)_MODULUS_(\d+)_PRESSURE_(\d+)\.json$", re.IGNORECASE
)
UNITY_MESH_NAME = re.compile(
    r"^(FEM|XPBD)_Patient(\d+)_(\d+)kPa_(\d+)mmHg"
    r"(?:\.obj|\.disp\.json|\.obj\.meta|\.disp\.json\.meta)$",
    re.IGNORECASE,
)


def _add_displacement(grid: vtk.vtkUnstructuredGrid, rest_m: np.ndarray | None) -> None:
    if rest_m is None:
        return
    points_m = grid_points_m(grid)
    if points_m.shape != rest_m.shape:
        return
    magnitude_mm = np.linalg.norm(points_m - rest_m, axis=1) * 1.0e3
    array = numpy_to_vtk(np.asarray(magnitude_mm, dtype=np.float32), deep=True)
    array.SetName("Displacement_mm")
    grid.GetPointData().AddArray(array)


def export_surface(source: Path, destination: Path, rest_m: np.ndarray | None = None) -> dict:
    grid = read_unstructured_grid(source)
    _add_displacement(grid, rest_m)

    surface_filter = vtk.vtkDataSetSurfaceFilter()
    surface_filter.SetInputData(grid)

    triangle_filter = vtk.vtkTriangleFilter()
    triangle_filter.SetInputConnection(surface_filter.GetOutputPort())

    transform = vtk.vtkTransform()
    transform.Scale(MM_TO_M, MM_TO_M, MM_TO_M)
    transform_filter = vtk.vtkTransformFilter()
    transform_filter.SetTransform(transform)
    transform_filter.SetInputConnection(triangle_filter.GetOutputPort())

    normals = vtk.vtkPolyDataNormals()
    normals.SetInputConnection(transform_filter.GetOutputPort())
    normals.ConsistencyOn()
    normals.AutoOrientNormalsOn()
    normals.SplittingOff()
    normals.Update()

    polydata = normals.GetOutput()
    destination.parent.mkdir(parents=True, exist_ok=True)
    writer = vtk.vtkOBJWriter()
    writer.SetFileName(str(destination))
    writer.SetInputData(polydata)
    if writer.Write() != 1:
        raise OSError(f"OBJ 저장 실패: {destination}")

    displacement = None
    disp_array = polydata.GetPointData().GetArray("Displacement_mm")
    if disp_array is not None:
        displacement = vtk_to_numpy(disp_array).astype(float).tolist()
        disp_path = destination.with_name(destination.stem + ".disp.json")
        disp_path.write_text(json.dumps(displacement), encoding="utf-8")

    return {
        "source_vtk": str(source.resolve()),
        "output_obj": str(destination.resolve()),
        "vertices": polydata.GetNumberOfPoints(),
        "triangles": polydata.GetNumberOfPolys(),
        "bounds_m": list(polydata.GetBounds()),
        "coordinate_unit": "metre",
        "contents": "VTK 체적 메쉬에서 추출한 외부 삼각형 표면",
        "displacement_mm_file": str(destination.with_name(destination.stem + ".disp.json")) if displacement else None,
        "displacement_peak_mm": max(displacement) if displacement else None,
    }


def _obj_name(kind: str, patient_id: int, modulus: int, pressure: int) -> str:
    return f"{kind}_Patient{patient_id:02d}_{modulus}kPa_{pressure}mmHg.obj"


def _discover_latest_xpbd(stage_root: Path) -> dict[tuple[int, int, int], Path]:
    """연속체 stage3 JSON이 있는 최신 XPBD VTK만 고른다. 예전 30조건은 넣지 않는다."""
    found: dict[tuple[int, int, int], Path] = {}
    if not stage_root.exists():
        return found
    for json_path in stage_root.rglob("stage3_PATIENT_*.json"):
        match = STAGE3_NAME.search(json_path.name)
        if not match:
            continue
        payload = json.loads(json_path.read_text(encoding="utf-8"))
        if payload.get("solver") != "stable Neo-Hookean continuum XPBD":
            continue
        if not payload.get("xpbd_model_generated"):
            continue
        key = (int(match.group(1)), int(match.group(2)), int(match.group(3)))
        vtk_value = payload.get("result_vtk")
        vtk_path = Path(vtk_value) if vtk_value else json_path.parent / (
            f"XPBD_PATIENT_{key[0]:02d}_MODULUS_{key[1]}_PRESSURE_{key[2]}.vtk"
        )
        if not vtk_path.is_file():
            continue
        found[key] = vtk_path
    return found


def _cleanup_stale(output: Path, keep: set[tuple[str, int, int, int]]) -> list[str]:
    removed: list[str] = []
    if not output.exists():
        return removed
    for path in output.iterdir():
        match = UNITY_MESH_NAME.match(path.name)
        if not match:
            continue
        key = (
            match.group(1).upper(),
            int(match.group(2)),
            int(match.group(3)),
            int(match.group(4)),
        )
        if key in keep:
            continue
        path.unlink()
        removed.append(path.name)
    return removed


def _write_pair_status(
    stage_root: Path, output: Path, keys: list[tuple[int, int, int]]
) -> dict:
    rows = []
    for patient_id, modulus, pressure in keys:
        report = (
            stage_root
            / f"patient_{patient_id:02d}"
            / f"stage3_PATIENT_{patient_id:02d}_MODULUS_{modulus}_PRESSURE_{pressure}.json"
        )
        if not report.is_file():
            continue
        payload = json.loads(report.read_text(encoding="utf-8"))
        gate = payload.get("foundation_gate") or {}
        foundation = payload.get("foundation") or {}
        rows.append(
            {
                "patient": patient_id,
                "modulus": modulus,
                "pressure": pressure,
                "ratio": round(float(gate.get("displacement_ratio", 0.0)), 4),
                "cosine": round(float(foundation.get("mean_displacement_cosine", 0.0)), 4),
                "finalStepMm": round(float(foundation.get("final_step_mm", 0.0)), 4),
                "structure": 1 if gate.get("structure_pass") else 0,
                "magnitude": 1 if gate.get("magnitude_pass") else 0,
                "direction": 1 if gate.get("direction_pass") else 0,
                "equilibrium": 1 if gate.get("equilibrium_pass") else 0,
                "complete": 1 if gate.get("stage1_complete") else 0,
                "paperPass": 1 if gate.get("paper_accuracy_pass") else 0,
                "relativeRmse": round(float(foundation.get("relative_displacement_rmse", 0.0)), 4),
                "areaError": round(float(foundation.get("area_relative_error", 0.0)), 4),
            }
        )
    status = {
        "magMin": 0.5,
        "magMax": 1.5,
        "cosineMin": 0.7,
        "eqMm": 0.02,
        "rows": rows,
    }
    (output / "pair_status.json").write_text(
        json.dumps(status, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return status


def _already_exported(destination: Path) -> bool:
    return destination.exists() and destination.with_name(destination.stem + ".disp.json").exists()


def export_stage1(config_path: Path, output: Path, force: bool = False) -> dict:
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    data_root = dataset_root(config_path, config)
    stage_root = output_folder(config_path, config, "stages")
    xpbd_map = _discover_latest_xpbd(stage_root)
    patients = sorted({key[0] for key in xpbd_map})
    rest_cache: dict[int, np.ndarray] = {}
    cases = []
    skipped = 0
    exported = 0

    def rest_of(patient_id: int) -> np.ndarray:
        if patient_id not in rest_cache:
            rest_cache[patient_id] = load_reference_points(
                data_root / REFERENCE_COORDINATE_FILE, patient_id
            )
        return rest_cache[patient_id]

    jobs: list[tuple[str, int, int, int, Path]] = []
    keep: set[tuple[str, int, int, int]] = set()
    for patient_id, modulus, pressure in sorted(xpbd_map):
        fem_src = result_path(data_root, patient_id, modulus, pressure)
        if fem_src.exists():
            jobs.append(("FEM", patient_id, modulus, pressure, fem_src))
            keep.add(("FEM", patient_id, modulus, pressure))
        xpbd_src = xpbd_map[(patient_id, modulus, pressure)]
        jobs.append(("XPBD", patient_id, modulus, pressure, xpbd_src))
        keep.add(("XPBD", patient_id, modulus, pressure))

    for kind, patient_id, modulus, pressure, source in jobs:
        dest = output / _obj_name(kind, patient_id, modulus, pressure)
        if not force and _already_exported(dest):
            skipped += 1
            cases.append(
                {
                    "kind": kind,
                    "patient_id": patient_id,
                    "modulus_kpa": modulus,
                    "pressure_mmhg": pressure,
                    "skipped": True,
                    "output_obj": str(dest),
                }
            )
            continue
        record = export_surface(source, dest, rest_of(patient_id))
        record.update(
            {
                "kind": kind,
                "patient_id": patient_id,
                "modulus_kpa": modulus,
                "pressure_mmhg": pressure,
                "skipped": False,
            }
        )
        cases.append(record)
        exported += 1
        print(
            json.dumps(
                {
                    "exported": f"{kind} P{patient_id:02d} {modulus}kPa {pressure}mmHg",
                    "triangles": record["triangles"],
                    "peak_mm": record.get("displacement_peak_mm"),
                },
                ensure_ascii=False,
            )
        )

    removed = _cleanup_stale(output, keep)
    latest_pairs = [
        {"patient_id": p, "modulus_kpa": m, "pressure_mmhg": pr}
        for p, m, pr in sorted(xpbd_map)
    ]
    _write_pair_status(stage_root, output, sorted(xpbd_map))
    manifest = {
        "description": (
            "Unity 2단계: 최신 연속체 XPBD(stage3)와 같은 조건 FEM만 내보낸다. "
            "예전 30조건 솔버 결과는 넣지 않는다."
        ),
        "patients": patients,
        "pressures_mmhg": sorted({key[2] for key in xpbd_map}),
        "moduli_kpa": sorted({key[1] for key in xpbd_map}),
        "latest_pairs": latest_pairs,
        "criteria": {
            "magnitude_ratio": [0.5, 1.5],
            "direction_cosine_min": 0.70,
            "equilibrium_step_mm": 0.02,
            "structure": "뒤집힌 사면체 없음, 고정점 유지",
        },
        "pair_status_file": str(output / "pair_status.json"),
        "exported": exported,
        "skipped_existing": skipped,
        "removed_stale_count": len(removed),
        "cases": cases,
        "note": (
            "stage3 JSON이 있는 조건만 Unity에 둔다. "
            "환자 01~10은 FEM과 같이 20·30·35 mmHg × 강성 5종을 목표로 한다."
        ),
    }
    (output / "mesh_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="VTK 체적 메쉬를 Unity용 OBJ 표면으로 변환")
    parser.add_argument("--config", type=Path, default=Path("config.yaml"))
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--fem", type=Path, default=None)
    parser.add_argument("--xpbd", type=Path, default=None)
    parser.add_argument(
        "--force",
        action="store_true",
        help="이미 있는 OBJ도 최신 VTK로 다시 만든다",
    )
    args = parser.parse_args()
    config_path = args.config.resolve()
    if args.fem is not None and args.xpbd is not None:
        output = (args.output or Path("unity_export")).resolve()
        fem = export_surface(args.fem.resolve(), output / "FEM_Patient01_206kPa_20mmHg.obj")
        xpbd = export_surface(args.xpbd.resolve(), output / "XPBD_Patient01_206kPa_20mmHg.obj")
        print(json.dumps({"fem": fem, "xpbd": xpbd}, ensure_ascii=True, indent=2))
        return
    unity_models = config_path.parents[1] / "My project" / "Assets" / "Models"
    output = (args.output or unity_models).resolve()
    manifest = export_stage1(config_path, output, force=args.force)
    print(
        json.dumps(
            {
                "wrote": str(output / "mesh_manifest.json"),
                "patients": manifest["patients"],
                "latest_pairs": manifest["latest_pairs"],
                "exported": manifest["exported"],
                "skipped_existing": manifest["skipped_existing"],
                "removed_stale_count": manifest["removed_stale_count"],
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
