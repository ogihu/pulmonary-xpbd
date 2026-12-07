from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path

import pandas as pd
import yaml

from .calibrate import settings_from_config
from .continuum_xpbd import continuum_kwargs, run_continuum_xpbd
from .evaluate import evaluate_result
from .project_paths import dataset_root, output_folder
from .vtk_loader import (
    build_xpbd_mesh,
    grid_points_m,
    read_unstructured_grid,
    result_path,
    write_result_vtk,
)
from .xpbd_solver import run_xpbd


def _split_name(patient: int, config: dict) -> str:
    experiment = config["experiment"]
    if patient in experiment["calibration_patients"]:
        return "calibration"
    if patient in experiment["validation_patients"]:
        return "validation"
    if patient in experiment["test_patients"]:
        return "test"
    return "other"


def run(
    config_path: Path,
    limit: int | None = None,
    write_vtk_override: bool | None = None,
    model: str = "baseline",
) -> pd.DataFrame:
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    root = dataset_root(config_path, config)
    calibration_file = output_folder(config_path, config, "calibration") / "best_multipliers.json"
    if calibration_file.exists():
        multipliers = json.loads(calibration_file.read_text(encoding="utf-8"))
    else:
        default = float(config["solver"]["edge_compliance_multiplier"])
        multipliers = {str(modulus): default for modulus in config["experiment"]["moduli_kpa"]}

    write_vtk_enabled = (
        bool(config["output"]["write_vtk"])
        if write_vtk_override is None
        else write_vtk_override
    )
    if model not in {"baseline", "continuum"}:
        raise ValueError(f"지원하지 않는 solver model: {model}")
    settings_section = "continuum_solver" if model == "continuum" else "solver"
    base_settings = settings_from_config(config, settings_section)
    continuum_config = config.get("continuum_solver", {})
    records: list[dict] = []
    completed = 0
    for patient in config["experiment"]["patients"]:
        mesh = build_xpbd_mesh(root, patient)
        for modulus in config["experiment"]["moduli_kpa"]:
            multiplier = float(multipliers[str(modulus)])
            settings = replace(
                base_settings,
                edge_compliance_multiplier=multiplier,
                volume_compliance_multiplier=multiplier,
            )
            for pressure in config["experiment"]["pressures_mmhg"]:
                target_path = result_path(root, patient, modulus, pressure)
                fem_points = grid_points_m(read_unstructured_grid(target_path))
                if model == "continuum":
                    result = run_continuum_xpbd(
                        mesh,
                        modulus,
                        pressure,
                        settings,
                        **continuum_kwargs(config),
                    )
                else:
                    result = run_xpbd(mesh, modulus, pressure, settings)
                metrics = evaluate_result(mesh, fem_points, result)
                record = {
                    "solver_model": model,
                    "patient_id": patient,
                    "split": _split_name(patient, config),
                    "modulus_kpa": modulus,
                    "pressure_mmhg": pressure,
                    "compliance_multiplier": (
                        multiplier
                        if model == "baseline"
                        else float(continuum_config.get("energy_compliance", 1.0))
                    ),
                    **metrics,
                }
                records.append(record)
                print(
                    f"P{patient:02d} E={modulus} P={pressure}: "
                    f"RMSE={metrics['position_rmse_mm']:.4f} mm, "
                    f"NRMSE={metrics['normalized_rmse']:.5f}, "
                    f"time={result.elapsed_seconds:.3f}s"
                )
                if write_vtk_enabled:
                    destination = (
                        output_folder(config_path, config, model)
                        / "vtk"
                        / f"XPBD_{model.upper()}_PATIENT_{patient:02d}_MODULUS_{modulus}_PRESSURE_{pressure}.vtk"
                    )
                    write_result_vtk(
                        target_path,
                        destination,
                        result.points_m,
                        mesh.rest_points_m,
                        fem_points,
                    )
                completed += 1
                if limit is not None and completed >= limit:
                    return pd.DataFrame.from_records(records)
    return pd.DataFrame.from_records(records)


def main() -> None:
    parser = argparse.ArgumentParser(description="VTK–XPBD FEM 비교 실험")
    parser.add_argument("--config", type=Path, default=Path("config.yaml"))
    parser.add_argument("--limit", type=int)
    parser.add_argument("--no-vtk", action="store_true")
    parser.add_argument(
        "--model", choices=("baseline", "continuum"), default="baseline"
    )
    args = parser.parse_args()
    config_path = args.config.resolve()
    frame = run(
        config_path,
        limit=args.limit,
        write_vtk_override=False if args.no_vtk else None,
        model=args.model,
    )
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    output = output_folder(config_path, config, args.model)
    output.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output / "experiment_results.csv", index=False)
    summary = (
        frame.groupby("split")
        .agg(
            cases=("normalized_rmse", "size"),
            mean_normalized_rmse=("normalized_rmse", "mean"),
            mean_position_rmse_mm=("position_rmse_mm", "mean"),
            mean_relative_displacement_rmse=("relative_displacement_rmse", "mean"),
            mean_area_relative_error=("area_relative_error", "mean"),
            mean_displacement_cosine=("mean_displacement_cosine", "mean"),
            mean_elapsed_seconds=("elapsed_seconds", "mean"),
            convergence_rate=("converged", "mean"),
            minimum_jacobian=("minimum_jacobian", "min"),
        )
        .reset_index()
    )
    summary.to_csv(output / "split_summary.csv", index=False)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
