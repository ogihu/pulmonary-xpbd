from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from .evaluate import evaluate_result
from .project_paths import dataset_root, output_folder
from .vtk_loader import build_xpbd_mesh, grid_points_m, read_unstructured_grid, result_path
from .xpbd_solver import SolverSettings, run_xpbd


def settings_from_config(config: dict, section: str = "solver") -> SolverSettings:
    solver = config[section]
    material = config["material"]
    return SolverSettings(
        dt_seconds=float(solver["dt_seconds"]),
        steps=int(solver["steps"]),
        iterations=int(solver["iterations"]),
        damping=float(solver["damping"]),
        convergence_tolerance_m=float(solver["convergence_tolerance_m"]),
        convergence_window=int(solver["convergence_window"]),
        maximum_displacement_m=float(solver["maximum_displacement_m"]),
        density_kg_m3=float(material["density_kg_m3"]),
        poisson_ratio=float(material["poisson_ratio"]),
        baseline_pressure_mmhg=float(material["baseline_pressure_mmhg"]),
        edge_compliance_multiplier=float(solver.get("edge_compliance_multiplier", 1.0)),
        volume_compliance_multiplier=float(solver.get("volume_compliance_multiplier", 1.0)),
    )


def calibrate(config_path: Path) -> tuple[pd.DataFrame, dict[str, float]]:
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    root = dataset_root(config_path, config)
    patients = config["experiment"]["calibration_patients"]
    moduli = config["experiment"]["moduli_kpa"]
    pressure = int(config["calibration"]["pressure_mmhg"])
    candidates = [float(value) for value in config["calibration"]["multipliers"]]
    base_settings = settings_from_config(config)
    meshes = {patient: build_xpbd_mesh(root, patient) for patient in patients}
    records: list[dict] = []

    for modulus in moduli:
        for multiplier in candidates:
            patient_errors: list[float] = []
            for patient in patients:
                mesh = meshes[patient]
                target_path = result_path(root, patient, modulus, pressure)
                fem_points = grid_points_m(read_unstructured_grid(target_path))
                settings = replace(
                    base_settings,
                    edge_compliance_multiplier=multiplier,
                    volume_compliance_multiplier=multiplier,
                )
                result = run_xpbd(mesh, modulus, pressure, settings)
                metrics = evaluate_result(mesh, fem_points, result)
                patient_errors.append(float(metrics["normalized_rmse"]))
                records.append(
                    {
                        "patient_id": patient,
                        "modulus_kpa": modulus,
                        "pressure_mmhg": pressure,
                        "multiplier": multiplier,
                        **metrics,
                    }
                )
                print(
                    f"calibration P{patient:02d} E={modulus} multiplier={multiplier:g} "
                    f"NRMSE={metrics['normalized_rmse']:.6f}"
                )

    frame = pd.DataFrame.from_records(records)
    best: dict[str, float] = {}
    for modulus, group in frame.groupby("modulus_kpa"):
        means = group.groupby("multiplier")["normalized_rmse"].mean()
        best[str(int(modulus))] = float(means.idxmin())
    return frame, best


def main() -> None:
    parser = argparse.ArgumentParser(description="XPBD compliance 보정")
    parser.add_argument("--config", type=Path, default=Path("config.yaml"))
    args = parser.parse_args()
    config_path = args.config.resolve()
    frame, best = calibrate(config_path)
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    output = output_folder(config_path, config, "calibration")
    output.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output / "calibration_results.csv", index=False)
    (output / "best_multipliers.json").write_text(
        json.dumps(best, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("best multipliers:", json.dumps(best, ensure_ascii=False))


if __name__ == "__main__":
    main()
