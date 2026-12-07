"""환자 01의 다시 푼 칸을 유니티 표면 변위로 보낸다."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import yaml

from .evaluate import paper_accuracy_pass
from .project_paths import REFERENCE_COORDINATE_FILE, dataset_root, output_folder
from .vtk_loader import grid_points_m, load_reference_points, read_unstructured_grid

PAIRS = (
    (206, 20),
    (206, 30),
    (206, 35),
    (268, 20),
    (268, 30),
    (268, 35),
    (350, 20),
    (350, 30),
    (350, 35),
    (680, 20),
    (680, 30),
    (680, 35),
    (1640, 20),
    (1640, 30),
    (1640, 35),
)


def _surface_delta(rest: np.ndarray, deformed: np.ndarray, surface: np.ndarray) -> np.ndarray:
    lookup = {
        (float(point[0]), float(point[1]), float(point[2])): index
        for index, point in enumerate(np.round(rest, 6))
    }
    delta = np.zeros((len(surface), 3), dtype=np.float64)
    missed = 0
    volume_delta = deformed - rest
    for index, point in enumerate(np.round(surface, 6)):
        node = lookup.get((float(point[0]), float(point[1]), float(point[2])))
        if node is None:
            missed += 1
            continue
        delta[index] = volume_delta[node]
    if missed:
        raise RuntimeError(f"표면 정점 {missed}개를 체적 노드에 맞추지 못했습니다.")
    return np.round(delta, 6)


def _obj_vertices(path: Path) -> np.ndarray:
    rows = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        if not raw.startswith("v "):
            continue
        parts = raw.split()
        rows.append((float(parts[1]), float(parts[2]), float(parts[3])))
    return np.asarray(rows, dtype=np.float64)


def _metrics(validation: Path, stages: Path, modulus: int, pressure: int) -> dict:
    cell = validation / "patient01_cells" / f"E{modulus}_P{pressure}.json"
    if cell.is_file():
        return json.loads(cell.read_text(encoding="utf-8"))
    stage3 = stages / "patient_01" / f"stage3_PATIENT_01_MODULUS_{modulus}_PRESSURE_{pressure}.json"
    payload = json.loads(stage3.read_text(encoding="utf-8"))
    foundation = payload["foundation"]
    return {
        "relative_displacement_rmse": foundation["relative_displacement_rmse"],
        "area_relative_error": foundation["area_relative_error"],
        "mean_displacement_cosine": foundation["mean_displacement_cosine"],
        "paper_accuracy_pass": payload["foundation_gate"]["paper_accuracy_pass"],
    }


def main() -> None:
    config_path = Path(__file__).resolve().parents[1] / "config.yaml"
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    root = dataset_root(config_path, config)
    validation = output_folder(config_path, config, "validation")
    stages = output_folder(config_path, config, "stages")
    models = config_path.parents[1] / "PulseOrganSim" / "Assets" / "Models"
    rest = load_reference_points(root / REFERENCE_COORDINATE_FILE, 1)
    surface = _obj_vertices(models / "Organ_Patient01_rest.obj")
    rows = []
    errors = []
    for modulus, pressure in PAIRS:
        vtk_path = (
            stages
            / "patient_01"
            / f"XPBD_PATIENT_01_MODULUS_{modulus}_PRESSURE_{pressure}.vtk"
        )
        if not vtk_path.is_file():
            raise SystemExit(f"다시 푼 VTK가 없습니다: {vtk_path.name}")
        deformed = grid_points_m(read_unstructured_grid(vtk_path))
        delta = _surface_delta(rest, deformed, surface)
        metric = _metrics(validation, stages, modulus, pressure)
        passed = bool(metric["paper_accuracy_pass"]) if "paper_accuracy_pass" in metric else paper_accuracy_pass(metric)
        rows.append(
            {
                "modulus_kpa": modulus,
                "pressure_mmhg": pressure,
                "delta": delta.reshape(-1).tolist(),
            }
        )
        errors.append(
            {
                "modulus_kpa": modulus,
                "pressure_mmhg": pressure,
                "area_relative_error": float(metric["area_relative_error"]),
                "relative_displacement_rmse": float(metric["relative_displacement_rmse"]),
                "paper_pass": 1 if passed else 0,
                "solved": 1,
            }
        )
    (models / "Patient01_solved_fields.json").write_text(
        json.dumps({"rows": rows}, ensure_ascii=False),
        encoding="utf-8",
    )
    (models / "Patient01_scale_error.json").write_text(
        json.dumps({"rows": errors}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    report = {
        "patient_id": 1,
        "constitutive": "linear_elastic",
        "energy_compliance": 1.55,
        "solved_cells": len(rows),
        "paper_pass_count": sum(row["paper_pass"] for row in errors),
        "rows": [
            {key: value for key, value in row.items() if key != "delta"}
            for row in errors
        ],
    }
    destination = validation / "patient01_resolved_grid.json"
    destination.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        json.dumps(
            {
                "cells": len(rows),
                "pass": report["paper_pass_count"],
                "path": str(destination),
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
