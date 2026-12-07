from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import vtk
import yaml
from vtk.util.numpy_support import vtk_to_numpy

from .project_paths import dataset_root, output_folder
from .vtk_loader import FIXED_ARRAYS, INNER_ARRAY, grid_points_m, read_unstructured_grid, result_path

ALL_PATIENTS = tuple(range(1, 61))
ALL_MODULI_KPA = (206, 268, 350, 680, 1640)
ALL_PRESSURES_MMHG = (20, 30, 35)


def _topology_hash(grid: vtk.vtkUnstructuredGrid) -> str:
    cells = grid.GetCells()
    digest = hashlib.sha256()
    digest.update(vtk_to_numpy(cells.GetConnectivityArray()).tobytes())
    digest.update(vtk_to_numpy(cells.GetOffsetsArray()).tobytes())
    return digest.hexdigest()


def _load_all_reference_points(path: Path) -> dict[int, np.ndarray]:
    references: dict[int, np.ndarray] = {}
    with path.open("r", encoding="utf-8") as handle:
        for patient_id, line in enumerate(handle, start=1):
            values = np.fromstring(line, sep=" ", dtype=np.float64)
            if values.size % 3:
                raise ValueError(f"Patient {patient_id:02d}: 기준 좌표가 3의 배수가 아닙니다.")
            references[patient_id] = values.reshape((-1, 3)) * 1.0e-3
    return references


def _normalise_patient_id(value: object) -> int:
    text = str(value).strip()
    digits = "".join(character for character in text if character.isdigit())
    if not digits:
        raise ValueError(f"환자 번호를 해석할 수 없습니다: {value!r}")
    return int(digits)


def build_manifest(config_path: Path) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    root = dataset_root(config_path, config)
    references = _load_all_reference_points(root / config["dataset"]["reference_txt"])
    if set(references) != set(ALL_PATIENTS):
        raise ValueError(f"기준 좌표 환자 수가 60명이 아닙니다: {len(references)}")

    characteristics = pd.read_excel(root / config["dataset"]["patient_xlsx"])
    characteristics = characteristics.copy()
    characteristics["patient_id"] = characteristics["patient"].map(_normalise_patient_id)
    characteristics_by_id = characteristics.set_index("patient_id", drop=False)

    records: list[dict] = []
    missing_files: list[str] = []
    for patient_id in ALL_PATIENTS:
        reference = references[patient_id]
        patient_info = (
            characteristics_by_id.loc[patient_id]
            if patient_id in characteristics_by_id.index
            else pd.Series(dtype=object)
        )
        for modulus_kpa in ALL_MODULI_KPA:
            for pressure_mmhg in ALL_PRESSURES_MMHG:
                path = result_path(root, patient_id, modulus_kpa, pressure_mmhg)
                if not path.exists():
                    missing_files.append(str(path))
                    continue
                grid = read_unstructured_grid(path)
                points = grid_points_m(grid)
                node_match = len(points) == len(reference)
                if node_match:
                    displacement = np.linalg.norm(points - reference, axis=1)
                    mean_displacement_mm = float(displacement.mean() * 1.0e3)
                    max_displacement_mm = float(displacement.max() * 1.0e3)
                else:
                    mean_displacement_mm = float("nan")
                    max_displacement_mm = float("nan")

                mask_counts: dict[str, int] = {}
                missing_arrays: list[str] = []
                for name in (*FIXED_ARRAYS, INNER_ARRAY):
                    array = grid.GetPointData().GetArray(name)
                    if array is None:
                        missing_arrays.append(name)
                        mask_counts[name] = 0
                    else:
                        mask_counts[name] = int(np.count_nonzero(vtk_to_numpy(array)))

                records.append(
                    {
                        "patient_id": patient_id,
                        "modulus_kpa": modulus_kpa,
                        "pressure_mmhg": pressure_mmhg,
                        "relative_path": path.relative_to(root).as_posix(),
                        "file_size_bytes": path.stat().st_size,
                        "points": grid.GetNumberOfPoints(),
                        "wedge_cells": grid.GetNumberOfCells(),
                        "reference_points": len(reference),
                        "reference_node_match": node_match,
                        "topology_sha256": _topology_hash(grid),
                        "lpa_fixed_nodes": mask_counts[FIXED_ARRAYS[0]],
                        "rpa_fixed_nodes": mask_counts[FIXED_ARRAYS[1]],
                        "rvot_fixed_nodes": mask_counts[FIXED_ARRAYS[2]],
                        "inner_pressure_nodes": mask_counts[INNER_ARRAY],
                        "missing_required_arrays": ";".join(missing_arrays),
                        "mean_displacement_mm": mean_displacement_mm,
                        "max_displacement_mm": max_displacement_mm,
                        "age_in_cmr": patient_info.get("age in cmr", np.nan),
                        "group": patient_info.get("group", ""),
                        "sex": patient_info.get("sex", ""),
                        "bsa_mosteller": patient_info.get("BSA mosteller", np.nan),
                    }
                )

    manifest = pd.DataFrame.from_records(records)
    monotonic_issues: list[dict] = []
    if not manifest.empty:
        for (patient_id, pressure), group in manifest.groupby(["patient_id", "pressure_mmhg"]):
            ordered = group.sort_values("modulus_kpa")
            values = ordered["mean_displacement_mm"].to_numpy(dtype=float)
            increases = np.flatnonzero(np.diff(values) > 1.0e-9)
            if increases.size:
                monotonic_issues.append(
                    {
                        "patient_id": int(patient_id),
                        "pressure_mmhg": int(pressure),
                        "moduli_kpa": ordered["modulus_kpa"].astype(int).tolist(),
                        "mean_displacement_mm": values.tolist(),
                        "violating_transitions": [
                            f"{int(ordered.iloc[index]['modulus_kpa'])}"
                            f"->{int(ordered.iloc[index + 1]['modulus_kpa'])}"
                            for index in increases
                        ],
                    }
                )

    issue_counts: dict[int, int] = {}
    for issue in monotonic_issues:
        patient_id = int(issue["patient_id"])
        issue_counts[patient_id] = issue_counts.get(patient_id, 0) + 1

    patient_rows: list[dict] = []
    for patient_id in ALL_PATIENTS:
        group = manifest[manifest["patient_id"] == patient_id]
        patient_rows.append(
            {
                "patient_id": patient_id,
                "conditions_found": len(group),
                "points": int(group["points"].iloc[0]) if len(group) else 0,
                "wedge_cells": int(group["wedge_cells"].iloc[0]) if len(group) else 0,
                "reference_points": len(references[patient_id]),
                "unique_topologies": int(group["topology_sha256"].nunique()) if len(group) else 0,
                "all_reference_nodes_match": bool(group["reference_node_match"].all()) if len(group) else False,
                "all_required_arrays_present": bool(
                    group["missing_required_arrays"].fillna("").eq("").all()
                ) if len(group) else False,
                "lpa_fixed_nodes": int(group["lpa_fixed_nodes"].iloc[0]) if len(group) else 0,
                "rpa_fixed_nodes": int(group["rpa_fixed_nodes"].iloc[0]) if len(group) else 0,
                "rvot_fixed_nodes": int(group["rvot_fixed_nodes"].iloc[0]) if len(group) else 0,
                "inner_pressure_nodes": int(group["inner_pressure_nodes"].iloc[0]) if len(group) else 0,
                "non_monotonic_pressure_cases": issue_counts.get(patient_id, 0),
            }
        )
    patient_summary = pd.DataFrame.from_records(patient_rows)

    completion = {
        "expected_conditions": 900,
        "conditions_found": int(len(manifest)),
        "missing_condition_files": missing_files,
        "reference_patients": len(references),
        "patient_characteristic_rows": int(len(characteristics)),
        "patients_with_single_topology": int((patient_summary["unique_topologies"] == 1).sum()),
        "reference_node_mismatches": int((~manifest["reference_node_match"]).sum()),
        "conditions_missing_required_arrays": int(
            (~manifest["missing_required_arrays"].fillna("").eq("")).sum()
        ),
        "non_monotonic_patient_pressure_cases": len(monotonic_issues),
        "non_monotonic_details": monotonic_issues,
        "stage1_pass": bool(
            len(manifest) == 900
            and not missing_files
            and (patient_summary["unique_topologies"] == 1).all()
            and manifest["reference_node_match"].all()
            and manifest["missing_required_arrays"].fillna("").eq("").all()
        ),
    }
    return manifest, patient_summary, completion


def main() -> None:
    parser = argparse.ArgumentParser(description="PULSE 전체 원본 데이터 manifest 및 QC 생성")
    parser.add_argument("--config", type=Path, default=Path("config.yaml"))
    args = parser.parse_args()
    config_path = args.config.resolve()
    manifest, patient_summary, report = build_manifest(config_path)
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    output = output_folder(config_path, config, "data_qc")
    output.mkdir(parents=True, exist_ok=True)
    manifest.to_csv(output / "data_manifest.csv", index=False)
    patient_summary.to_csv(output / "patient_mesh_summary.csv", index=False)
    (output / "data_qc_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps({key: value for key, value in report.items() if key != "non_monotonic_details"}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
