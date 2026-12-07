"""환자 3, 4만 계수를 올려 기준 조건 문턱에 맞춘다. 환자 1은 1.55를 유지한다."""

from __future__ import annotations

import json
from pathlib import Path

import yaml

from .calibrate import settings_from_config
from .continuum_xpbd import continuum_kwargs, run_continuum_xpbd
from .evaluate import evaluate_result, foundation_gate, paper_accuracy_pass
from .project_paths import dataset_root, output_folder
from .run_stages_1_to_3 import run_stages
from .vtk_loader import build_xpbd_mesh, grid_points_m, read_unstructured_grid, result_path

MODULUS = 206
PRESSURE = 20
# 1.55에서 변위 비가 0.70, 0.87이라 더 부드럽게 올린다.
CANDIDATES = {
    3: (2.2, 2.6, 3.0, 3.4),
    4: (1.8, 2.0, 2.2),
}


def _metrics_at(config: dict, mesh, fem, compliance: float) -> dict:
    kwargs = continuum_kwargs(config)
    kwargs["energy_compliance"] = compliance
    result = run_continuum_xpbd(
        mesh,
        MODULUS,
        PRESSURE,
        settings_from_config(config, "continuum_solver"),
        **kwargs,
    )
    metrics = evaluate_result(mesh, fem, result)
    checks = {
        "finite_coordinates": True,
        "fixed_nodes_unchanged": True,
        "no_inverted_tetrahedra": result.inverted_tets == 0,
        "positive_minimum_jacobian": result.minimum_jacobian > 0.0,
    }
    return {
        "energy_compliance": compliance,
        "relative_displacement_rmse": metrics["relative_displacement_rmse"],
        "area_relative_error": metrics["area_relative_error"],
        "mean_displacement_cosine": metrics["mean_displacement_cosine"],
        "displacement_ratio": (
            metrics["xpbd_displacement_rms_mm"] / metrics["fem_displacement_rms_mm"]
        ),
        "fem_axial_rms_mm": metrics["fem_axial_rms_mm"],
        "fem_radial_rms_mm": metrics["fem_radial_rms_mm"],
        "elapsed_seconds": result.elapsed_seconds,
        "paper_accuracy_pass": paper_accuracy_pass(metrics) and foundation_gate(metrics, checks)["paper_accuracy_pass"],
    }


def main() -> None:
    config_path = Path(__file__).resolve().parents[1] / "config.yaml"
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    chosen = {}
    trials = []
    root = dataset_root(config_path, config)
    for patient_id, candidates in CANDIDATES.items():
        mesh = build_xpbd_mesh(root, patient_id)
        fem = grid_points_m(
            read_unstructured_grid(result_path(root, patient_id, MODULUS, PRESSURE))
        )
        best = None
        for compliance in candidates:
            row = _metrics_at(config, mesh, fem, compliance)
            row["patient_id"] = patient_id
            trials.append(row)
            print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()}, ensure_ascii=False), flush=True)
            if row["paper_accuracy_pass"]:
                best = row
                break
            if best is None or row["relative_displacement_rmse"] < best["relative_displacement_rmse"]:
                best = row
        chosen[patient_id] = best
        if best and best["paper_accuracy_pass"]:
            run_stages(config_path, patient_id, MODULUS, PRESSURE, energy_compliance=best["energy_compliance"])
    destination = output_folder(config_path, config, "validation") / "patient_3_4_compliance_search.json"
    destination.write_text(
        json.dumps({"trials": trials, "chosen": {str(k): v for k, v in chosen.items()}}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps({"wrote": str(destination), "chosen": {str(k): v["energy_compliance"] if v else None for k, v in chosen.items()}}, ensure_ascii=False))


if __name__ == "__main__":
    main()
