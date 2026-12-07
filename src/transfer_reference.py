"""환자 01에 잠근 계수로 다른 환자의 기준 조건만 풀어 통과 비율을 잰다.

15개 강성·압력은 다시 맞추지 않는다. 계수도 환자마다 바꾸지 않는다.
"""

from __future__ import annotations

import json
from pathlib import Path

import yaml

from .project_paths import output_folder
from .raise_reference_standard import _sync_pair_status
from .run_stages_1_to_3 import run_stages

REFERENCE_PATIENT = 1
TRANSFER_PATIENTS = (2, 3, 4, 5)
MODULUS = 206
PRESSURE = 20


def _row(patient_id: int, stage3: dict, source: str) -> dict:
    foundation = stage3["foundation"]
    gate = stage3["foundation_gate"]
    return {
        "patient_id": patient_id,
        "modulus_kpa": MODULUS,
        "pressure_mmhg": PRESSURE,
        "source": source,
        "elapsed_seconds": stage3.get("elapsed_seconds"),
        "relative_displacement_rmse": foundation["relative_displacement_rmse"],
        "area_relative_error": foundation["area_relative_error"],
        "mean_displacement_cosine": foundation["mean_displacement_cosine"],
        "displacement_ratio": foundation["displacement_ratio"],
        "paper_accuracy_pass": bool(gate["paper_accuracy_pass"]),
        "retuned": False,
    }


def main() -> None:
    config_path = Path(__file__).resolve().parents[1] / "config.yaml"
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    stage_root = output_folder(config_path, config, "stages")
    reference_path = (
        stage_root
        / f"patient_{REFERENCE_PATIENT:02d}"
        / f"stage3_PATIENT_{REFERENCE_PATIENT:02d}_MODULUS_{MODULUS}_PRESSURE_{PRESSURE}.json"
    )
    reference = json.loads(reference_path.read_text(encoding="utf-8"))
    rows = [_row(REFERENCE_PATIENT, reference, "stored locked solve")]
    failures = []
    for patient_id in TRANSFER_PATIENTS:
        try:
            overview = run_stages(config_path, patient_id, MODULUS, PRESSURE)
            rows.append(_row(patient_id, overview["stage3"], "same coefficients, no retune"))
        except Exception as exc:
            failures.append({"patient_id": patient_id, "error": str(exc)})
    passed = sum(1 for row in rows if row["paper_accuracy_pass"])
    report = {
        "protocol": (
            "Patient 01 energy_compliance 1.55, 206 kPa, 20 mmHg. "
            "Other patients use the same config and are not retuned."
        ),
        "conditions_per_patient": 1,
        "skipped": "14 non-reference modulus-pressure cells",
        "paper_gate": reference["foundation_gate"].get("paper_gate"),
        "rows": rows,
        "failures": failures,
        "evaluated_patients": len(rows),
        "paper_pass_count": passed,
        "paper_pass_rate": passed / len(rows) if rows else 0.0,
        "claim": (
            "통과 비율은 잠근 계수가 다른 환자의 같은 FEM 조건으로 옮아가는지 보여 준다. "
            "실물 CMR 일치는 포함하지 않는다."
        ),
    }
    destination = output_folder(config_path, config, "validation")
    destination.mkdir(parents=True, exist_ok=True)
    path = destination / "patient_transfer_206kPa_20mmHg.json"
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    _sync_pair_status(
        stage_root,
        config_path.parents[1] / "My project" / "Assets" / "Models" / "pair_status.json",
    )
    brief = {
        "path": str(path),
        "paper_pass_count": passed,
        "evaluated_patients": len(rows),
        "failures": failures,
        "rows": [
            {
                "patient_id": row["patient_id"],
                "relative_displacement_rmse": round(row["relative_displacement_rmse"], 4),
                "area_relative_error": round(row["area_relative_error"], 4),
                "cosine": round(row["mean_displacement_cosine"], 4),
                "paper_accuracy_pass": row["paper_accuracy_pass"],
                "elapsed_seconds": None
                if row["elapsed_seconds"] is None
                else round(float(row["elapsed_seconds"]), 1),
            }
            for row in rows
        ],
    }
    print(json.dumps(brief, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
