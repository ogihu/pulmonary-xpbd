from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from vtk.util.numpy_support import vtk_to_numpy

from .project_paths import dataset_root, output_folder
from .vtk_loader import (
    FIXED_ARRAYS,
    INNER_ARRAY,
    grid_points_m,
    iter_condition_paths,
    load_reference_points,
    read_unstructured_grid,
)


def _hash_topology(grid) -> str:
    cells = grid.GetCells()
    digest = hashlib.sha256()
    digest.update(vtk_to_numpy(cells.GetConnectivityArray()).tobytes())
    digest.update(vtk_to_numpy(cells.GetOffsetsArray()).tobytes())
    return digest.hexdigest()


def validate(config_path: Path) -> tuple[pd.DataFrame, dict]:
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    root = dataset_root(config_path, config)
    patients = config["experiment"]["patients"]
    all_moduli = (206, 268, 350, 680, 1640)
    all_pressures = (20, 30, 35)
    records: list[dict] = []
    patient_summaries: dict[str, dict] = {}

    for patient_id in patients:
        reference = load_reference_points(root / config["dataset"]["reference_txt"], patient_id)
        topology_hashes: set[str] = set()
        point_counts: set[int] = set()
        fixed_counts: dict[str, int] = {}
        for pid, modulus, pressure, path in iter_condition_paths(
            root, [patient_id], all_moduli, all_pressures
        ):
            if not path.exists():
                raise FileNotFoundError(path)
            grid = read_unstructured_grid(path)
            points = grid_points_m(grid)
            if len(points) != len(reference):
                raise ValueError(f"{path.name}: 기준 좌표와 노드 수가 다릅니다.")
            topology_hashes.add(_hash_topology(grid))
            point_counts.add(len(points))
            displacement = np.linalg.norm(points - reference, axis=1)
            records.append(
                {
                    "patient_id": pid,
                    "modulus_kpa": modulus,
                    "pressure_mmhg": pressure,
                    "points": len(points),
                    "cells": grid.GetNumberOfCells(),
                    "mean_displacement_mm": displacement.mean() * 1.0e3,
                    "max_displacement_mm": displacement.max() * 1.0e3,
                }
            )
            if not fixed_counts:
                for name in (*FIXED_ARRAYS, INNER_ARRAY):
                    array = grid.GetPointData().GetArray(name)
                    if array is None:
                        raise KeyError(f"{path.name}: {name} 배열이 없습니다.")
                    fixed_counts[name] = int(np.count_nonzero(vtk_to_numpy(array)))
        if len(topology_hashes) != 1 or len(point_counts) != 1:
            raise ValueError(f"Patient {patient_id:02d}: 15개 조건의 위상이 다릅니다.")
        patient_summaries[f"{patient_id:02d}"] = {
            "points": point_counts.pop(),
            "conditions": 15,
            "same_topology": True,
            "mask_counts": fixed_counts,
        }

    frame = pd.DataFrame.from_records(records)
    non_monotonic: list[dict] = []
    for (patient_id, pressure), group in frame.groupby(["patient_id", "pressure_mmhg"]):
        ordered = group.sort_values("modulus_kpa")
        values = ordered["mean_displacement_mm"].to_numpy()
        if np.any(np.diff(values) > 0.0):
            non_monotonic.append(
                {
                    "patient_id": int(patient_id),
                    "pressure_mmhg": int(pressure),
                    "moduli_kpa": ordered["modulus_kpa"].tolist(),
                    "mean_displacement_mm": values.tolist(),
                }
            )

    summary = {
        "root": str(root),
        "patients": patients,
        "validated_conditions": len(frame),
        "all_files_present": True,
        "same_topology_within_patient": True,
        "patients_detail": patient_summaries,
        "non_monotonic_cases": non_monotonic,
    }
    return frame, summary


def main() -> None:
    parser = argparse.ArgumentParser(description="PULSE VTK 데이터 정합성 검사")
    parser.add_argument("--config", type=Path, default=Path("config.yaml"))
    args = parser.parse_args()
    frame, summary = validate(args.config.resolve())
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    output = output_folder(args.config.resolve(), config, "validation")
    output.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output / "condition_summary.csv", index=False)
    (output / "validation_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
