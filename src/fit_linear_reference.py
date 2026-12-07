"""선형 탄성 XPBD의 계수를 환자 01에서 잡고, 같은 값으로 환자 2–5를 푼다."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import yaml

from .calibrate import settings_from_config
from .continuum_xpbd import continuum_kwargs, run_continuum_xpbd
from .evaluate import evaluate_result, paper_accuracy_pass
from .project_paths import dataset_root, output_folder
from .run_stages_1_to_3 import run_stages
from .vtk_loader import build_xpbd_mesh, grid_points_m, read_unstructured_grid, result_path

MODULUS = 206
PRESSURE = 20
CANDIDATES = (1.0, 1.55, 0.6, 2.2)


def _score(row: dict) -> tuple:
    passed = 1 if row["paper_accuracy_pass"] else 0
    return (passed, -row["relative_displacement_rmse"], -row["area_relative_error"])


def main() -> None:
    config_path = Path(__file__).resolve().parents[1] / "config.yaml"
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    root = dataset_root(config_path, config)
    stage_root = output_folder(config_path, config, "stages")
    reference_json = (
        stage_root
        / "patient_01"
        / "stage3_PATIENT_01_MODULUS_206_PRESSURE_20.json"
    )
    backup = reference_json.with_name("stage3_PATIENT_01_MODULUS_206_PRESSURE_20_neohookean.json")
    if reference_json.is_file() and not backup.is_file():
        shutil.copyfile(reference_json, backup)

    mesh = build_xpbd_mesh(root, 1)
    fem = grid_points_m(read_unstructured_grid(result_path(root, 1, MODULUS, PRESSURE)))
    settings = settings_from_config(config, "continuum_solver")
    base_kwargs = continuum_kwargs(config)
    base_kwargs["constitutive"] = "linear_elastic"
    trials = []
    for compliance in CANDIDATES:
        kwargs = dict(base_kwargs)
        kwargs["energy_compliance"] = compliance
        try:
            result = run_continuum_xpbd(mesh, MODULUS, PRESSURE, settings, **kwargs)
            metrics = evaluate_result(mesh, fem, result)
        except FloatingPointError as exc:
            trials.append({"energy_compliance": compliance, "error": str(exc), "paper_accuracy_pass": False, "relative_displacement_rmse": 99.0, "area_relative_error": 99.0})
            print(json.dumps(trials[-1], ensure_ascii=False), flush=True)
            continue
        row = {
            "energy_compliance": compliance,
            "relative_displacement_rmse": metrics["relative_displacement_rmse"],
            "area_relative_error": metrics["area_relative_error"],
            "mean_displacement_cosine": metrics["mean_displacement_cosine"],
            "displacement_ratio": metrics["xpbd_displacement_rms_mm"] / metrics["fem_displacement_rms_mm"],
            "paper_accuracy_pass": paper_accuracy_pass(metrics),
            "elapsed_seconds": result.elapsed_seconds,
        }
        trials.append(row)
        print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()}, ensure_ascii=False), flush=True)
        if row["paper_accuracy_pass"] and row["relative_displacement_rmse"] <= 0.12:
            break

    usable = [row for row in trials if "displacement_ratio" in row]
    if not usable:
        raise RuntimeError("선형 탄성 후보가 모두 발산했습니다.")
    best = max(usable, key=_score)
    rows = []
    for patient_id in (1, 2, 3, 4, 5):
        overview = run_stages(
            config_path,
            patient_id,
            MODULUS,
            PRESSURE,
            energy_compliance=best["energy_compliance"],
        )
        foundation = overview["stage3"]["foundation"]
        rows.append(
            {
                "patient_id": patient_id,
                "relative_displacement_rmse": foundation["relative_displacement_rmse"],
                "area_relative_error": foundation["area_relative_error"],
                "mean_displacement_cosine": foundation["mean_displacement_cosine"],
                "displacement_ratio": foundation["displacement_ratio"],
                "paper_accuracy_pass": overview["stage3"]["foundation_gate"]["paper_accuracy_pass"],
                "elapsed_seconds": overview["stage3"]["elapsed_seconds"],
            }
        )
        print(json.dumps({"saved": patient_id, "pass": rows[-1]["paper_accuracy_pass"], "rmse": round(rows[-1]["relative_displacement_rmse"], 4)}, ensure_ascii=False), flush=True)

    passed = sum(1 for row in rows if row["paper_accuracy_pass"])
    report = {
        "constitutive": "linear_elastic",
        "energy_compliance": best["energy_compliance"],
        "trials_patient_01": trials,
        "patients": rows,
        "paper_pass_count": passed,
        "limits_remaining": [
            "사면체로 나눈 격자이며 PULSE 쐐기 요소와 같지 않다.",
            "XPBD Gauss-Seidel이며 FEM Newton과 같지 않다.",
            "계수 α는 반복이 에너지를 끝까지 줄이지 못하는 보정이며 FEM 탄성계수가 아니다.",
            "다른 강성·압력 14칸은 다시 풀지 않았다.",
            "실물 CMR 측정면과 환자별 강성·압력 곡선은 이 데이터에 없다.",
        ],
    }
    destination = output_folder(config_path, config, "validation") / "linear_elastic_206kPa_20mmHg.json"
    destination.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"compliance": best["energy_compliance"], "pass": f"{passed}/5", "path": str(destination)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
