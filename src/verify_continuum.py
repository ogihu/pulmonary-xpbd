from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import yaml

from .calibrate import settings_from_config
from .continuum_xpbd import continuum_kwargs, run_continuum_xpbd
from .evaluate import error_chain_assessment, evaluate_result
from .project_paths import dataset_root, output_folder
from .vtk_loader import (
    build_xpbd_mesh,
    grid_points_m,
    read_unstructured_grid,
    result_path,
    write_result_vtk,
)


def verify(config_path: Path) -> dict:
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    root = dataset_root(config_path, config)
    evaluation = config["evaluation"]
    mesh = build_xpbd_mesh(root, 1)
    target_path = result_path(root, 1, 206, 20)
    fem_points = grid_points_m(read_unstructured_grid(target_path))
    settings = settings_from_config(config, "continuum_solver")

    kwargs = continuum_kwargs(config)
    result = run_continuum_xpbd(
        mesh,
        206,
        20,
        settings,
        **kwargs,
    )
    metrics = evaluate_result(mesh, fem_points, result)

    refined_settings = replace(
        settings,
        dt_seconds=settings.dt_seconds / 2.0,
        steps=settings.steps * 2,
    )
    refined = run_continuum_xpbd(
        mesh,
        206,
        20,
        refined_settings,
        **kwargs,
    )
    displacement_rms = float(
        np.sqrt(np.mean(np.sum((result.points_m - mesh.rest_points_m) ** 2, axis=1)))
    )
    refined_displacement_rms = float(
        np.sqrt(np.mean(np.sum((refined.points_m - mesh.rest_points_m) ** 2, axis=1)))
    )
    sensitivity = (
        abs(refined_displacement_rms - displacement_rms) / refined_displacement_rms
        if refined_displacement_rms > 0.0
        else float("nan")
    )

    checks = {
        "converged": bool(result.converged),
        "relative_displacement_rmse": bool(
            metrics["relative_displacement_rmse"]
            <= float(evaluation["target_relative_displacement_rmse"])
        ),
        "normalized_rmse": bool(
            metrics["normalized_rmse"] <= float(evaluation["target_normalized_rmse"])
        ),
        "area_relative_error": bool(
            metrics["area_relative_error"] <= float(evaluation["target_area_relative_error"])
        ),
        "displacement_direction": bool(
            metrics["mean_displacement_cosine"]
            >= float(evaluation["target_displacement_cosine"])
        ),
        "fixed_nodes": bool(metrics["maximum_fixed_node_motion_m"] <= 1.0e-10),
        "positive_jacobians": bool(result.inverted_tets == 0 and result.minimum_jacobian > 0.0),
        "volume_change": bool(
            abs(result.relative_volume_change)
            <= float(evaluation["maximum_relative_volume_change"])
        ),
        "time_step_sensitivity": bool(np.isfinite(sensitivity) and sensitivity <= 0.02),
    }
    report = {
        "case": {"patient_id": 1, "modulus_kpa": 206, "pressure_mmhg": 20},
        "metrics": metrics,
        "refined_run": {
            "dt_seconds": refined_settings.dt_seconds,
            "steps": refined_settings.steps,
            "iterations": refined_settings.iterations,
            "displacement_rms_mm": refined_displacement_rms * 1.0e3,
            "minimum_jacobian": refined.minimum_jacobian,
            "inverted_tets": refined.inverted_tets,
        },
        "time_step_sensitivity": sensitivity,
        "checks": checks,
        "error_chain": error_chain_assessment(metrics),
        "xpbd_equals_reality": False,
        "stage2_single_case_pass": bool(all(checks.values())),
    }

    output = output_folder(config_path, config, "continuum") / "verification"
    output.mkdir(parents=True, exist_ok=True)
    (output / "patient01_206_20_verification.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    write_result_vtk(
        target_path,
        output / "XPBD_CONTINUUM_PATIENT_01_MODULUS_206_PRESSURE_20.vtk",
        result.points_m,
        mesh.rest_points_m,
        fem_points,
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="연속체 XPBD 단일 조건 검증")
    parser.add_argument("--config", type=Path, default=Path("config.yaml"))
    args = parser.parse_args()
    report = verify(args.config.resolve())
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
