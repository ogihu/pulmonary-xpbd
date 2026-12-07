"""60명 FEM을 환자 1·2·5의 둘레 팽창 기준으로 가른다. XPBD는 풀지 않는다."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from .project_paths import REFERENCE_COORDINATE_FILE, dataset_root, output_folder
from .vtk_loader import (
    FIXED_ARRAYS,
    MM_TO_M,
    _point_array,
    grid_points_m,
    read_unstructured_grid,
    result_path,
)

ANCHORS = (1, 2, 5)
KNOWN_OUTSIDE = (3, 4)


def _all_reference(path: Path) -> list[np.ndarray]:
    rows: list[np.ndarray] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            values = np.fromstring(line, sep=" ", dtype=np.float64)
            rows.append(values.reshape((-1, 3)) * MM_TO_M)
    return rows


def _features(root: Path, patient_id: int, rest: np.ndarray) -> dict:
    grid = read_unstructured_grid(result_path(root, patient_id, 206, 20))
    fem = grid_points_m(grid)
    if len(fem) != len(rest):
        raise ValueError(f"Patient {patient_id:02d}: 기준 {len(rest)}점, FEM {len(fem)}점")
    fixed = np.zeros(len(rest), dtype=bool)
    centres = {}
    for name in FIXED_ARRAYS:
        mask = _point_array(grid, name).astype(bool)
        fixed |= mask
        centres[name.split(":")[0]] = rest[mask].mean(axis=0)
    moving = ~fixed
    displacement = fem - rest
    magnitude = np.linalg.norm(displacement[moving], axis=1)
    mean_direction = displacement[moving].mean(axis=0)
    mean_norm = float(np.linalg.norm(mean_direction))
    rms = float(np.sqrt(np.mean(magnitude**2)))
    span = rest.max(axis=0) - rest.min(axis=0)
    return {
        "patient_id": patient_id,
        "nodes": int(len(rest)),
        "bbox_diagonal_mm": float(np.linalg.norm(span) * 1.0e3),
        "lpa_rpa_end_distance_mm": float(np.linalg.norm(centres["LPA"] - centres["RPA"]) * 1.0e3),
        "fem_displacement_rms_mm": rms * 1.0e3,
        "fem_net_direction_fraction": mean_norm / rms if rms > 0.0 else float("nan"),
    }


def main() -> None:
    config_path = Path(__file__).resolve().parents[1] / "config.yaml"
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    root = dataset_root(config_path, config)
    references = _all_reference(root / REFERENCE_COORDINATE_FILE)
    if len(references) != 60:
        raise RuntimeError(f"기준 좌표 행이 60이 아닙니다: {len(references)}")
    table = pd.read_excel(root / config["dataset"]["patient_xlsx"])
    table.columns = [str(column).strip() for column in table.columns]
    id_column = "patient" if "patient" in table.columns else table.columns[0]
    clinical = {}
    for _, info in table.iterrows():
        patient_id = int(str(info[id_column]).replace("Patient", ""))
        clinical[patient_id] = {
            "group": None if pd.isna(info.get("group")) else str(info.get("group")),
            "age": None if pd.isna(info.get("age in cmr")) else float(info.get("age in cmr")),
            "sex": None if pd.isna(info.get("sex")) else str(info.get("sex")),
            "repair": None
            if pd.isna(info.get("surgical repair type"))
            else str(info.get("surgical repair type")),
        }
    rows = []
    for patient_id, rest in enumerate(references, start=1):
        row = _features(root, patient_id, rest)
        row.update(clinical.get(patient_id, {}))
        rows.append(row)
        print(
            json.dumps(
                {
                    "patient": patient_id,
                    "net": round(row["fem_net_direction_fraction"], 3),
                    "rms": round(row["fem_displacement_rms_mm"], 2),
                },
                ensure_ascii=False,
            ),
            flush=True,
        )
    anchor_net = max(row["fem_net_direction_fraction"] for row in rows if row["patient_id"] in ANCHORS)
    for row in rows:
        row["inside_screen"] = bool(row["fem_net_direction_fraction"] <= anchor_net + 1.0e-12)
    selected = [row["patient_id"] for row in rows if row["inside_screen"]]
    outside = [row["patient_id"] for row in rows if not row["inside_screen"]]
    report = {
        "condition": "206 kPa, 20 mmHg FEM displacement, before any new XPBD solve",
        "rule": (
            "포함 기준은 환자 1, 2, 5의 FEM 순방향 비율 최댓값 이하다. "
            "이 값은 환자 6–60을 풀기 전에 고정한다. 환자 3, 4는 이 기준 밖이다."
        ),
        "anchor_patients": list(ANCHORS),
        "net_fraction_maximum": anchor_net,
        "known_outside_check": {
            patient_id: next(row["inside_screen"] for row in rows if row["patient_id"] == patient_id)
            for patient_id in KNOWN_OUTSIDE
        },
        "selected_patient_ids": selected,
        "outside_patient_ids": outside,
        "selected_count": len(selected),
        "patients": rows,
    }
    path = output_folder(config_path, config, "validation") / "radial_cohort_screen_60.json"
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        json.dumps(
            {
                "threshold": round(anchor_net, 4),
                "selected": selected,
                "outside_count": len(outside),
                "path": str(path),
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
