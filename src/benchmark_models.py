from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from .project_paths import output_folder


KEYS = ["patient_id", "modulus_kpa", "pressure_mmhg"]


def _model_summary(frame: pd.DataFrame, evaluation: dict) -> dict:
    finite_jacobians = frame["minimum_jacobian"].dropna()
    monotonic_violations: list[dict] = []
    for (patient_id, pressure), group in frame.groupby(["patient_id", "pressure_mmhg"]):
        ordered = group.sort_values("modulus_kpa")
        values = ordered["xpbd_displacement_rms_mm"].to_numpy(dtype=float)
        increases = np.flatnonzero(np.diff(values) > 1.0e-9)
        if increases.size:
            monotonic_violations.append(
                {
                    "patient_id": int(patient_id),
                    "pressure_mmhg": int(pressure),
                    "xpbd_displacement_rms_mm": values.tolist(),
                }
            )
    passes = (
        (frame["relative_displacement_rmse"] <= float(evaluation["target_relative_displacement_rmse"]))
        & (frame["normalized_rmse"] <= float(evaluation["target_normalized_rmse"]))
        & (frame["area_relative_error"] <= float(evaluation["target_area_relative_error"]))
        & (frame["mean_displacement_cosine"] >= float(evaluation["target_displacement_cosine"]))
        & (frame["inverted_tets"] == 0)
        & (
            frame["relative_volume_change"].abs()
            <= float(evaluation["maximum_relative_volume_change"])
        )
    )
    return {
        "cases": int(len(frame)),
        "mean_position_rmse_mm": float(frame["position_rmse_mm"].mean()),
        "mean_relative_displacement_rmse": float(frame["relative_displacement_rmse"].mean()),
        "mean_area_relative_error": float(frame["area_relative_error"].mean()),
        "mean_displacement_cosine": float(frame["mean_displacement_cosine"].mean()),
        "convergence_rate": float(frame["converged"].mean()),
        "criteria_pass_rate_excluding_convergence": float(passes.mean()),
        "inverted_tet_cases": int((frame["inverted_tets"] > 0).sum()),
        "minimum_jacobian": (
            float(finite_jacobians.min()) if len(finite_jacobians) else None
        ),
        "physical_monotonicity_violations": monotonic_violations,
    }


def benchmark(config_path: Path) -> tuple[pd.DataFrame, dict]:
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    baseline = pd.read_csv(
        output_folder(config_path, config, "baseline") / "experiment_results.csv"
    )
    continuum = pd.read_csv(
        output_folder(config_path, config, "continuum") / "experiment_results.csv"
    )
    comparison = baseline.merge(
        continuum,
        on=KEYS + ["split"],
        suffixes=("_baseline", "_continuum"),
        validate="one_to_one",
    )
    for metric in (
        "position_rmse_mm",
        "relative_displacement_rmse",
        "area_relative_error",
        "mean_displacement_cosine",
        "elapsed_seconds",
    ):
        comparison[f"{metric}_change"] = (
            comparison[f"{metric}_continuum"] - comparison[f"{metric}_baseline"]
        )

    baseline_summary = _model_summary(baseline, config["evaluation"])
    continuum_summary = _model_summary(continuum, config["evaluation"])
    report = {
        "baseline": baseline_summary,
        "continuum": continuum_summary,
        "continuum_improved_mean_relative_displacement_rmse": bool(
            continuum_summary["mean_relative_displacement_rmse"]
            < baseline_summary["mean_relative_displacement_rmse"]
        ),
        "continuum_improved_mean_area_error": bool(
            continuum_summary["mean_area_relative_error"]
            < baseline_summary["mean_area_relative_error"]
        ),
        "stage2_thirty_case_pass": bool(
            continuum_summary["convergence_rate"] == 1.0
            and continuum_summary["criteria_pass_rate_excluding_convergence"] == 1.0
            and not continuum_summary["physical_monotonicity_violations"]
        ),
    }
    return comparison, report


def main() -> None:
    parser = argparse.ArgumentParser(description="기준선과 연속체 XPBD 30개 조건 비교")
    parser.add_argument("--config", type=Path, default=Path("config.yaml"))
    args = parser.parse_args()
    config_path = args.config.resolve()
    comparison, report = benchmark(config_path)
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    output = output_folder(config_path, config, "benchmark")
    output.mkdir(parents=True, exist_ok=True)
    comparison.to_csv(output / "baseline_vs_continuum.csv", index=False)
    (output / "benchmark_summary.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
