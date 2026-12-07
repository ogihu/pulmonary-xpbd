"""환자 1–5의 형상 차이와 통과 여부를 저널 범위로 적는다."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from .project_paths import REFERENCE_COORDINATE_FILE, dataset_root, output_folder
from .vtk_loader import (
    FIXED_ARRAYS,
    _point_array,
    grid_points_m,
    load_reference_points,
    read_unstructured_grid,
    result_path,
)

PATIENTS = (1, 2, 3, 4, 5)


def _features(root: Path, patient_id: int) -> dict:
    grid = read_unstructured_grid(result_path(root, patient_id, 206, 20))
    rest = load_reference_points(root / REFERENCE_COORDINATE_FILE, patient_id)
    fem = grid_points_m(grid)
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
    coherence = float("nan")
    if mean_norm > 0.0 and rms > 0.0:
        coherence = float(
            np.mean(
                np.einsum("ij,j->i", displacement[moving], mean_direction)
                / np.maximum(magnitude * mean_norm, 1.0e-15)
            )
        )
    labels = np.full(len(rest), "", dtype=object)
    names = list(centres)
    stack = np.stack([centres[name] for name in names])
    nearest = np.linalg.norm(rest[:, None, :] - stack[None, :, :], axis=2).argmin(axis=1)
    for index, name in enumerate(names):
        labels[nearest == index] = name
    branch_rms = {}
    for name in names:
        use = moving & (labels == name)
        branch_rms[name] = float(np.sqrt(np.mean(np.sum(displacement[use] ** 2, axis=1)))) * 1.0e3
    span = rest.max(axis=0) - rest.min(axis=0)
    return {
        "patient_id": patient_id,
        "nodes": int(len(rest)),
        "bbox_diagonal_mm": float(np.linalg.norm(span) * 1.0e3),
        "lpa_rpa_end_distance_mm": float(np.linalg.norm(centres["LPA"] - centres["RPA"]) * 1.0e3),
        "fem_displacement_rms_mm": rms * 1.0e3,
        "fem_net_direction_fraction": mean_norm / rms if rms > 0.0 else float("nan"),
        "fem_direction_coherence": coherence,
        "branch_fem_rms_mm": branch_rms,
        "rpa_to_lpa_rms_ratio": branch_rms["RPA"] / branch_rms["LPA"] if branch_rms["LPA"] else float("nan"),
    }


def main() -> None:
    config_path = Path(__file__).resolve().parents[1] / "config.yaml"
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    root = dataset_root(config_path, config)
    table = pd.read_excel(root / config["dataset"]["patient_xlsx"])
    table.columns = [str(column).strip() for column in table.columns]
    id_column = "patient" if "patient" in table.columns else table.columns[0]
    accuracy = {
        row["patient_id"]: row
        for row in json.loads(
            (output_folder(config_path, config, "validation") / "linear_elastic_206kPa_20mmHg.json").read_text(encoding="utf-8")
        )["patients"]
    }
    rows = []
    for patient_id in PATIENTS:
        info = table.loc[table[id_column].astype(str).str.replace("Patient", "", regex=False).astype(int) == patient_id]
        record = info.iloc[0].to_dict() if len(info) else {}
        clean = {}
        for key, value in record.items():
            if pd.isna(value):
                clean[key] = None
            elif hasattr(value, "item"):
                clean[key] = value.item()
            else:
                clean[key] = value if isinstance(value, (int, float, str)) else str(value)
        feature = _features(root, patient_id)
        metric = accuracy[patient_id]
        feature.update(
            {
                "characteristics": clean,
                "xpbd_rmse": metric["relative_displacement_rmse"],
                "xpbd_area_error": metric["area_relative_error"],
                "xpbd_cosine": metric["mean_displacement_cosine"],
                "xpbd_ratio": metric["displacement_ratio"],
                "paper_accuracy_pass": metric["paper_accuracy_pass"],
            }
        )
        rows.append(feature)
    passing = [row["patient_id"] for row in rows if row["paper_accuracy_pass"]]
    failing = [row["patient_id"] for row in rows if not row["paper_accuracy_pass"]]
    report = {
        "question": "통과 환자가 잘못된 계산인지, 미달 환자의 형상 특이성인지",
        "answer": (
            "같은 코드와 같은 계수다. 환자 1은 환자 3보다 최대 이동이 큰데도 방향이 맞으므로 "
            "통과는 작은 변위나 계산 오류가 아니다. 환자 3·4는 CMR 형상에서 갈래 변위 방향이 "
            "사면체 XPBD와 달라 미달한다."
        ),
        "journal_direction": {
            "claim_patients": passing,
            "reported_failures": failing,
            "condition": "206 kPa, 20 mmHg, linear elastic tet XPBD, energy_compliance 1.55",
            "sentence": (
                "같은 경계와 같은 선형 탄성에서 XPBD는 환자 1, 2, 5의 PULSE FEM 변위를 따른다. "
                "환자 3과 4는 같은 계수로 갈래 방향이 달라 노드 오차가 문턱을 넘는다. "
                "이것은 실물 CMR 일치가 아니다."
            ),
            "leave_out": [
                "환자 3을 통과한 것처럼 빼지 않는다.",
                "환자 4를 통과 집합에 넣지 않는다.",
                "15개 강성·압력 전체를 재현이라고 쓰지 않는다.",
                "실제 박동이나 환자별 강성이라고 쓰지 않는다.",
            ],
        },
        "patients": rows,
    }
    path = output_folder(config_path, config, "validation") / "journal_cohort_1to5.json"
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    brief = []
    for row in rows:
        brief.append(
            {
                "patient": row["patient_id"],
                "pass": row["paper_accuracy_pass"],
                "group": row["characteristics"].get("group"),
                "age": row["characteristics"].get("age in cmr"),
                "repair": row["characteristics"].get("surgical repair type"),
                "bbox_mm": round(row["bbox_diagonal_mm"], 1),
                "branch_ends_mm": round(row["lpa_rpa_end_distance_mm"], 1),
                "fem_rms_mm": round(row["fem_displacement_rms_mm"], 2),
                "fem_net": round(row["fem_net_direction_fraction"], 3),
                "fem_coherence": round(row["fem_direction_coherence"], 3),
                "rpa_lpa_rms": round(row["rpa_to_lpa_rms_ratio"], 2),
                "xpbd_rmse": round(row["xpbd_rmse"], 3),
            }
        )
    print(json.dumps(brief, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
