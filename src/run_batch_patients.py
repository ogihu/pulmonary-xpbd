"""환자 구간의 최신 연속체 XPBD를 빠진 조건만 푼다."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .project_paths import output_folder
from .run_stages_1_to_3 import run_stages
from .stage1_foundation import MODULI
import yaml


def _stage3_path(stage_root: Path, patient: int, modulus: int, pressure: int) -> Path:
    return (
        stage_root
        / f"patient_{patient:02d}"
        / f"stage3_PATIENT_{patient:02d}_MODULUS_{modulus}_PRESSURE_{pressure}.json"
    )


def _is_latest(path: Path) -> bool:
    if not path.is_file():
        return False
    payload = json.loads(path.read_text(encoding="utf-8"))
    return (
        payload.get("solver") == "stable Neo-Hookean continuum XPBD"
        and bool(payload.get("xpbd_model_generated"))
        and int(payload.get("steps_completed") or 0) >= 200
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="환자 구간 연속체 XPBD 일괄 실행")
    parser.add_argument("--config", type=Path, default=Path("config.yaml"))
    parser.add_argument("--start", type=int, default=1)
    parser.add_argument("--end", type=int, default=10)
    parser.add_argument("--pressure", type=int, nargs="+", default=[20])
    parser.add_argument("--modulus", type=int, nargs="+", default=list(MODULI))
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    config_path = args.config.resolve()
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    stage_root = output_folder(config_path, config, "stages")
    jobs = [
        (patient, modulus, pressure)
        for pressure in args.pressure
        for patient in range(args.start, args.end + 1)
        for modulus in args.modulus
    ]
    rows = []
    for index, (patient, modulus, pressure) in enumerate(jobs, start=1):
        report = _stage3_path(stage_root, patient, modulus, pressure)
        if not args.force and _is_latest(report):
            payload = json.loads(report.read_text(encoding="utf-8"))
            gate = payload.get("foundation_gate") or {}
            row = {
                "skipped": True,
                "patient_id": patient,
                "modulus_kpa": modulus,
                "pressure_mmhg": pressure,
                "ratio": gate.get("displacement_ratio"),
                "stage1_complete": gate.get("stage1_complete"),
            }
            rows.append(row)
            print(json.dumps({"progress": f"{index}/{len(jobs)}", **row}, ensure_ascii=False), flush=True)
            continue
        overview = run_stages(config_path, patient, modulus, pressure)
        gate = overview["stage3"]["foundation_gate"]
        foundation = overview["stage3"]["foundation"]
        row = {
            "skipped": False,
            "patient_id": patient,
            "modulus_kpa": modulus,
            "pressure_mmhg": pressure,
            "ratio": gate.get("displacement_ratio"),
            "cosine": foundation.get("mean_displacement_cosine"),
            "final_step_mm": foundation.get("final_step_mm"),
            "stage1_complete": gate.get("stage1_complete"),
            "missing": gate.get("missing"),
            "elapsed_seconds": overview["stage3"].get("elapsed_seconds"),
        }
        rows.append(row)
        print(json.dumps({"progress": f"{index}/{len(jobs)}", **row}, ensure_ascii=False), flush=True)

    pressures = list(args.pressure)
    summary = {
        "pressure_mmhg": pressures if len(pressures) > 1 else pressures[0],
        "patients": list(range(args.start, args.end + 1)),
        "total": len(rows),
        "ran": sum(1 for row in rows if not row["skipped"]),
        "skipped": sum(1 for row in rows if row["skipped"]),
        "complete": sum(1 for row in rows if row.get("stage1_complete")),
        "rows": rows,
    }
    pressure_tag = "_".join(str(value) for value in pressures)
    destination = stage_root / f"batch_patients_{args.start:02d}_{args.end:02d}_{pressure_tag}mmHg.json"
    destination.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"wrote": str(destination), "ran": summary["ran"], "complete": summary["complete"]}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
