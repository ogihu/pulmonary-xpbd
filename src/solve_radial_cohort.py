"""둘레 팽창으로 가른 환자를 환자 1과 같은 계수로 푼다. 계수는 다시 맞추지 않는다."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import yaml

from .project_paths import output_folder
from .run_stages_1_to_3 import run_stages

MODULUS = 206
PRESSURE = 20
COMPLIANCE = 1.55


def _row(patient_id: int, overview: dict) -> dict:
    foundation = overview["stage3"]["foundation"]
    return {
        "patient_id": patient_id,
        "relative_displacement_rmse": foundation["relative_displacement_rmse"],
        "area_relative_error": foundation["area_relative_error"],
        "mean_displacement_cosine": foundation["mean_displacement_cosine"],
        "displacement_ratio": foundation["displacement_ratio"],
        "paper_accuracy_pass": overview["stage3"]["foundation_gate"]["paper_accuracy_pass"],
        "elapsed_seconds": overview["stage3"]["elapsed_seconds"],
        "energy_compliance": COMPLIANCE,
        "constitutive": "linear_elastic",
    }


def main() -> None:
    patient_ids = [int(value) for value in sys.argv[1:]]
    if not patient_ids:
        raise SystemExit("환자 번호를 인자로 주세요.")
    config_path = Path(__file__).resolve().parents[1] / "config.yaml"
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    folder = output_folder(config_path, config, "validation") / "radial_solves"
    folder.mkdir(parents=True, exist_ok=True)
    for patient_id in patient_ids:
        destination = folder / f"patient_{patient_id:02d}.json"
        if destination.is_file():
            print(json.dumps({"skip": patient_id}, ensure_ascii=False), flush=True)
            continue
        try:
            overview = run_stages(
                config_path,
                patient_id,
                MODULUS,
                PRESSURE,
                energy_compliance=COMPLIANCE,
            )
            row = _row(patient_id, overview)
        except Exception as exc:
            row = {
                "patient_id": patient_id,
                "error": f"{type(exc).__name__}: {exc}",
                "paper_accuracy_pass": False,
            }
        destination.write_text(json.dumps(row, ensure_ascii=False, indent=2), encoding="utf-8")
        shown = {
            key: (round(value, 4) if isinstance(value, float) else value)
            for key, value in row.items()
        }
        print(json.dumps(shown, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
