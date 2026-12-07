"""쐐기 대각선만 바꿔 환자 3을 다시 푼다. 환자 1이 나빠지면 저장하지 않는다."""

from __future__ import annotations

import json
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
BASELINE_RMSE = {"3": 0.5194672868872223, "1": 0.13684749109855057}
BASELINE_AREA = {"1": 0.0004949822814983665}


def _eval(config: dict, settings, kwargs, root: Path, patient_id: int, scheme: str) -> dict:
    mesh = build_xpbd_mesh(root, patient_id, tet_scheme=scheme)
    fem = grid_points_m(read_unstructured_grid(result_path(root, patient_id, MODULUS, PRESSURE)))
    result = run_continuum_xpbd(mesh, MODULUS, PRESSURE, settings, **kwargs)
    metrics = evaluate_result(mesh, fem, result)
    return {
        "patient_id": patient_id,
        "tet_scheme": scheme,
        "tet_count": int(len(mesh.tets)),
        "volume_m3": float(mesh.tet_rest_volumes_m3.sum()),
        "relative_displacement_rmse": metrics["relative_displacement_rmse"],
        "area_relative_error": metrics["area_relative_error"],
        "mean_displacement_cosine": metrics["mean_displacement_cosine"],
        "displacement_ratio": metrics["xpbd_displacement_rms_mm"] / metrics["fem_displacement_rms_mm"],
        "paper_accuracy_pass": paper_accuracy_pass(metrics),
        "elapsed_seconds": result.elapsed_seconds,
    }


def main() -> None:
    config_path = Path(__file__).resolve().parents[1] / "config.yaml"
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    root = dataset_root(config_path, config)
    settings = settings_from_config(config, "continuum_solver")
    kwargs = continuum_kwargs(config)
    reference = build_xpbd_mesh(root, 3, tet_scheme="vtk")
    reference_volume = float(reference.tet_rest_volumes_m3.sum())
    trials = []
    for scheme in ("diag_a", "diag_b"):
        row = _eval(config, settings, kwargs, root, 3, scheme)
        row["volume_ratio_to_vtk"] = row["volume_m3"] / reference_volume
        trials.append(row)
        print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()}, ensure_ascii=False), flush=True)

    valid = [row for row in trials if abs(row["volume_ratio_to_vtk"] - 1.0) < 0.01]
    better = [
        row for row in valid
        if row["relative_displacement_rmse"] < BASELINE_RMSE["3"] - 0.02
        and row["mean_displacement_cosine"] >= 0.864
    ]
    adopted = None
    patient_rows = []
    if better:
        chosen = min(better, key=lambda row: row["relative_displacement_rmse"])
        patient_one = _eval(config, settings, kwargs, root, 1, chosen["tet_scheme"])
        patient_rows.append(patient_one)
        print(json.dumps({"patient_01": {k: (round(v, 4) if isinstance(v, float) else v) for k, v in patient_one.items()}}, ensure_ascii=False), flush=True)
        keeps_reference = (
            patient_one["relative_displacement_rmse"] <= BASELINE_RMSE["1"] + 0.003
            and patient_one["area_relative_error"] <= max(0.005, BASELINE_AREA["1"] * 5)
            and patient_one["paper_accuracy_pass"]
        )
        if keeps_reference:
            adopted = chosen["tet_scheme"]
            for patient_id in (1, 2, 3, 4, 5):
                overview = run_stages(
                    config_path, patient_id, MODULUS, PRESSURE, tet_scheme=adopted
                )
                foundation = overview["stage3"]["foundation"]
                patient_rows.append(
                    {
                        "patient_id": patient_id,
                        "saved": True,
                        "relative_displacement_rmse": foundation["relative_displacement_rmse"],
                        "area_relative_error": foundation["area_relative_error"],
                        "mean_displacement_cosine": foundation["mean_displacement_cosine"],
                        "paper_accuracy_pass": overview["stage3"]["foundation_gate"]["paper_accuracy_pass"],
                    }
                )
    report = {
        "baseline_tet_scheme": "vtk",
        "baseline_patient_3_rmse": BASELINE_RMSE["3"],
        "trials_patient_3": trials,
        "adopted_tet_scheme": adopted,
        "patient_checks": patient_rows,
        "decision": (
            "대각선 분할을 저장했다."
            if adopted
            else "환자 3의 노드 오차가 줄지 않거나 환자 1이 나빠져 기존 vtk 분할을 유지한다."
        ),
    }
    path = output_folder(config_path, config, "validation") / "wedge_diagonal_206kPa_20mmHg.json"
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"adopted": adopted, "decision": report["decision"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
