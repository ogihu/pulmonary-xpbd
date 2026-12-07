"""환자 01의 강성·압력 칸을 같은 계수로 다시 푼다."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import yaml

from .project_paths import output_folder
from .run_stages_1_to_3 import run_stages

COMPLIANCE = 1.55


def main() -> None:
    numbers = [int(value) for value in sys.argv[1:]]
    if len(numbers) < 2 or len(numbers) % 2:
        raise SystemExit("강성 압력 쌍을 인자로 주세요.")
    pairs = list(zip(numbers[0::2], numbers[1::2]))
    config_path = Path(__file__).resolve().parents[1] / "config.yaml"
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    folder = output_folder(config_path, config, "validation") / "patient01_cells"
    folder.mkdir(parents=True, exist_ok=True)
    for modulus, pressure in pairs:
        destination = folder / f"E{modulus}_P{pressure}.json"
        if destination.is_file():
            print(json.dumps({"skip": [modulus, pressure]}, ensure_ascii=False), flush=True)
            continue
        overview = run_stages(
            config_path,
            1,
            modulus,
            pressure,
            energy_compliance=COMPLIANCE,
        )
        foundation = overview["stage3"]["foundation"]
        row = {
            "patient_id": 1,
            "modulus_kpa": modulus,
            "pressure_mmhg": pressure,
            "relative_displacement_rmse": foundation["relative_displacement_rmse"],
            "area_relative_error": foundation["area_relative_error"],
            "mean_displacement_cosine": foundation["mean_displacement_cosine"],
            "displacement_ratio": foundation["displacement_ratio"],
            "paper_accuracy_pass": overview["stage3"]["foundation_gate"]["paper_accuracy_pass"],
            "elapsed_seconds": overview["stage3"]["elapsed_seconds"],
            "energy_compliance": COMPLIANCE,
            "constitutive": "linear_elastic",
            "source": "re-solved linear elastic tet XPBD",
        }
        destination.write_text(json.dumps(row, ensure_ascii=False, indent=2), encoding="utf-8")
        print(
            json.dumps(
                {
                    "modulus": modulus,
                    "pressure": pressure,
                    "rmse": round(row["relative_displacement_rmse"], 4),
                    "area": round(row["area_relative_error"], 4),
                    "pass": row["paper_accuracy_pass"],
                },
                ensure_ascii=False,
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()
