from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import yaml

from .project_paths import output_folder


def create_report(config_path: Path) -> dict:
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    output = output_folder(config_path, config, "summary")
    output.mkdir(parents=True, exist_ok=True)
    frame = pd.read_csv(
        output_folder(config_path, config, "baseline") / "experiment_results.csv"
    )
    nrmse_target = float(config["evaluation"]["target_normalized_rmse"])
    area_target = float(config["evaluation"]["target_area_relative_error"])

    summary = {
        "cases": int(len(frame)),
        "patients": sorted(frame["patient_id"].unique().astype(int).tolist()),
        "mean_position_rmse_mm": float(frame["position_rmse_mm"].mean()),
        "mean_normalized_rmse": float(frame["normalized_rmse"].mean()),
        "normalized_rmse_pass_rate": float((frame["normalized_rmse"] <= nrmse_target).mean()),
        "mean_relative_displacement_rmse": float(frame["relative_displacement_rmse"].mean()),
        "mean_area_relative_error": float(frame["area_relative_error"].mean()),
        "area_error_pass_rate": float((frame["area_relative_error"] <= area_target).mean()),
        "mean_solver_steps_per_second": float(frame["solver_steps_per_second"].mean()),
        "convergence_rate": float(frame["converged"].mean()),
        "interpretation": (
            "전체 형상 크기 기준 NRMSE와 실제 변위 크기 기준 상대오차를 함께 해석해야 합니다. "
            "중앙 단면적은 자동 근사 지표이며 임상 CMR 단면적과 동일하지 않습니다. "
            "XPBD 대 FEM 오차와 PULSE FEM 대 CMR 오차를 더해도 XPBD가 실물과 같아지지 않습니다. "
            "기준 칸 이외의 화면 팽창은 선형 배율이고, 그 FEM 대비 오차는 "
            "patient01_linear_scale_vs_fem.json에 있습니다."
        ),
    }
    (output / "result_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    labels = frame.apply(
        lambda row: f"P{int(row.patient_id):02d}-E{int(row.modulus_kpa)}-P{int(row.pressure_mmhg)}",
        axis=1,
    )
    figure, axes = plt.subplots(2, 1, figsize=(14, 9), constrained_layout=True)
    axes[0].bar(range(len(frame)), frame["normalized_rmse"] * 100.0)
    axes[0].axhline(nrmse_target * 100.0, color="red", linestyle="--", label="5% target")
    axes[0].set_ylabel("Normalized RMSE (%)")
    axes[0].legend()
    axes[0].grid(axis="y", alpha=0.3)
    axes[1].bar(range(len(frame)), frame["relative_displacement_rmse"] * 100.0)
    axes[1].set_ylabel("Displacement-relative RMSE (%)")
    axes[1].set_xticks(range(len(frame)), labels, rotation=90, fontsize=7)
    axes[1].grid(axis="y", alpha=0.3)
    figure.savefig(output / "accuracy_summary.png", dpi=160)
    plt.close(figure)

    figure, axis = plt.subplots(figsize=(8, 5), constrained_layout=True)
    grouped = frame.groupby(["modulus_kpa", "pressure_mmhg"])["position_rmse_mm"].mean().unstack()
    grouped.plot(kind="bar", ax=axis)
    axis.set_ylabel("Mean position RMSE (mm)")
    axis.set_xlabel("Elastic modulus (kPa)")
    axis.grid(axis="y", alpha=0.3)
    figure.savefig(output / "condition_rmse.png", dpi=160)
    plt.close(figure)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="XPBD 실험 결과 보고서 생성")
    parser.add_argument("--config", type=Path, default=Path("config.yaml"))
    args = parser.parse_args()
    summary = create_report(args.config.resolve())
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
