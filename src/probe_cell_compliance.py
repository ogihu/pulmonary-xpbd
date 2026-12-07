"""다른 압력에서 계수를 바꿔 발산하는지 확인한다. 결과는 저장하지 않는다."""

from __future__ import annotations

import json
import sys
from pathlib import Path

from dataclasses import replace

import yaml

from .calibrate import settings_from_config
from .continuum_xpbd import continuum_kwargs, run_continuum_xpbd
from .evaluate import evaluate_result, paper_accuracy_pass
from .project_paths import dataset_root
from .vtk_loader import build_xpbd_mesh, grid_points_m, read_unstructured_grid, result_path


def main() -> None:
    modulus = int(sys.argv[1])
    pressure = int(sys.argv[2])
    compliance = float(sys.argv[3])
    iterations = int(sys.argv[4]) if len(sys.argv) > 4 else None
    config_path = Path(__file__).resolve().parents[1] / "config.yaml"
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    root = dataset_root(config_path, config)
    patient_id = int(sys.argv[5]) if len(sys.argv) > 5 else 1
    mesh = build_xpbd_mesh(root, patient_id)
    fem = grid_points_m(read_unstructured_grid(result_path(root, patient_id, modulus, pressure)))
    settings = settings_from_config(config, "continuum_solver")
    if iterations is not None:
        settings = replace(settings, iterations=iterations)
    kwargs = continuum_kwargs(config)
    kwargs["constitutive"] = "linear_elastic"
    kwargs["energy_compliance"] = compliance
    try:
        result = run_continuum_xpbd(mesh, modulus, pressure, settings, **kwargs)
    except FloatingPointError as exc:
        print(json.dumps({"modulus": modulus, "pressure": pressure, "compliance": compliance, "error": str(exc)}, ensure_ascii=False))
        return
    metrics = evaluate_result(mesh, fem, result)
    print(
        json.dumps(
            {
                "patient_id": patient_id,
                "modulus": modulus,
                "pressure": pressure,
                "compliance": compliance,
                "rmse": round(metrics["relative_displacement_rmse"], 4),
                "area": round(metrics["area_relative_error"], 4),
                "cosine": round(metrics["mean_displacement_cosine"], 4),
                "ratio": round(metrics["xpbd_displacement_rms_mm"] / metrics["fem_displacement_rms_mm"], 4),
                "pass": paper_accuracy_pass(metrics),
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
