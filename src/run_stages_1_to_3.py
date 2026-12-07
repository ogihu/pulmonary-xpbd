from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from .calibrate import settings_from_config
from .continuum_xpbd import continuum_kwargs, run_continuum_xpbd
from .evaluate import error_chain_assessment, evaluate_result, foundation_gate
from .project_paths import dataset_root, output_folder
from .vtk_loader import (
    build_xpbd_mesh,
    grid_points_m,
    read_unstructured_grid,
    result_path,
    write_result_vtk,
)


def _write_json(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def run_stages(
    config_path: Path,
    patient_id: int,
    modulus_kpa: int,
    pressure_mmhg: int,
    energy_compliance: float | None = None,
    tet_scheme: str = "vtk",
) -> dict:
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    root = dataset_root(config_path, config)
    output = (
        output_folder(config_path, config, "stages")
        / f"patient_{patient_id:02d}"
    )
    output.mkdir(parents=True, exist_ok=True)

    manifest_path = output_folder(config_path, config, "data_qc") / "data_manifest.csv"
    qc_path = output_folder(config_path, config, "data_qc") / "data_qc_report.json"
    if not manifest_path.exists() or not qc_path.exists():
        raise FileNotFoundError(
            "1단계 QC 산출물이 없습니다. 먼저 `python -m src.build_manifest`를 실행하세요."
        )
    manifest = pd.read_csv(manifest_path)
    qc = json.loads(qc_path.read_text(encoding="utf-8"))
    selected = manifest[
        (manifest["patient_id"] == patient_id)
        & (manifest["modulus_kpa"] == modulus_kpa)
        & (manifest["pressure_mmhg"] == pressure_mmhg)
    ]
    if len(selected) != 1:
        raise ValueError("선택한 환자·강성·압력 조건을 manifest에서 하나로 찾지 못했습니다.")
    stage1 = {
        "stage": "4.1 기존 데이터 확보",
        "reference_shapes": 60,
        "fem_deformed_shapes": int(len(manifest)),
        "patients": int(manifest["patient_id"].nunique()),
        "moduli_kpa": sorted(manifest["modulus_kpa"].unique().astype(int).tolist()),
        "pressures_mmhg": sorted(
            manifest["pressure_mmhg"].unique().astype(int).tolist()
        ),
        "selected_condition": {
            "patient_id": patient_id,
            "modulus_kpa": modulus_kpa,
            "pressure_mmhg": pressure_mmhg,
            "relative_path": selected.iloc[0]["relative_path"],
        },
        "data_qc_pass": bool(qc["stage1_pass"]),
    }
    _write_json(output / "stage1_dataset_summary.json", stage1)

    mesh = build_xpbd_mesh(root, patient_id, tet_scheme=tet_scheme)
    target_path = result_path(root, patient_id, modulus_kpa, pressure_mmhg)
    fem_points = grid_points_m(read_unstructured_grid(target_path))
    fem_displacement = np.linalg.norm(fem_points - mesh.rest_points_m, axis=1)
    stage2_checks = {
        "reference_node_match": bool(len(mesh.rest_points_m) == len(fem_points)),
        "all_positive_rest_tets": bool(np.all(mesh.tet_rest_volumes_m3 > 0.0)),
        "fixed_boundary_present": bool(np.any(mesh.fixed_mask)),
        "pressure_surface_present": bool(len(mesh.pressure_triangles) > 0),
    }
    stage2 = {
        "stage": "4.2 FEM 기준 모델 정리",
        "patient_id": patient_id,
        "fem_vtk": str(target_path),
        "points": len(mesh.rest_points_m),
        "wedge_cells": len(mesh.wedges),
        "tetrahedra_for_xpbd": len(mesh.tets),
        "fixed_nodes": int(mesh.fixed_mask.sum()),
        "inner_pressure_nodes": int(mesh.inner_mask.sum()),
        "pressure_triangles": len(mesh.pressure_triangles),
        "fem_mean_displacement_mm": float(fem_displacement.mean() * 1.0e3),
        "fem_max_displacement_mm": float(fem_displacement.max() * 1.0e3),
        "checks": stage2_checks,
        "fem_reference_ready": bool(all(stage2_checks.values())),
    }
    _write_json(output / "stage2_fem_reference_summary.json", stage2)

    settings = settings_from_config(config, "continuum_solver")
    solver_kwargs = continuum_kwargs(config)
    if energy_compliance is not None:
        solver_kwargs["energy_compliance"] = float(energy_compliance)
    result = run_continuum_xpbd(
        mesh,
        modulus_kpa,
        pressure_mmhg,
        settings,
        **solver_kwargs,
    )
    fixed_motion = float(
        np.linalg.norm(
            result.points_m[mesh.fixed_mask] - mesh.rest_points_m[mesh.fixed_mask],
            axis=1,
        ).max()
    )
    result_vtk = output / (
        f"XPBD_PATIENT_{patient_id:02d}_MODULUS_{modulus_kpa}"
        f"_PRESSURE_{pressure_mmhg}.vtk"
    )
    write_result_vtk(
        target_path,
        result_vtk,
        result.points_m,
        mesh.rest_points_m,
        fem_points,
    )
    metrics = evaluate_result(mesh, fem_points, result)
    stage3_checks = {
        "finite_coordinates": bool(np.isfinite(result.points_m).all()),
        "fixed_nodes_unchanged": bool(fixed_motion <= 1.0e-10),
        "no_inverted_tetrahedra": bool(result.inverted_tets == 0),
        "positive_minimum_jacobian": bool(result.minimum_jacobian > 0.0),
        "result_vtk_written": result_vtk.exists(),
    }
    stage3 = {
        "stage": "4.3 XPBD 모델 구축",
        "solver": (
            "linear elastic tet XPBD"
            if solver_kwargs.get("constitutive") == "linear_elastic"
            else "stable Neo-Hookean continuum XPBD"
        ),
        "constitutive": str(solver_kwargs.get("constitutive", "linear_elastic")),
        "tet_scheme": tet_scheme,
        "energy_compliance": float(solver_kwargs["energy_compliance"]),
        "initial_pressure_mmhg": float(config["material"]["baseline_pressure_mmhg"]),
        "target_pressure_mmhg": pressure_mmhg,
        "youngs_modulus_kpa": modulus_kpa,
        "poisson_ratio": float(config["material"]["poisson_ratio"]),
        "steps_completed": result.steps_completed,
        "constraint_iterations_per_step": settings.iterations,
        "elapsed_seconds": result.elapsed_seconds,
        "maximum_displacement_mm": result.maximum_displacement_m * 1.0e3,
        "minimum_jacobian": result.minimum_jacobian,
        "inverted_tetrahedra": result.inverted_tets,
        "relative_volume_change": result.relative_volume_change,
        "fixed_node_maximum_motion_m": fixed_motion,
        "iterative_equilibrium_converged": result.converged,
        "result_vtk": str(result_vtk),
        "checks": stage3_checks,
        "foundation": {
            "fem_displacement_rms_mm": metrics["fem_displacement_rms_mm"],
            "xpbd_displacement_rms_mm": metrics["xpbd_displacement_rms_mm"],
            "displacement_ratio": (
                metrics["xpbd_displacement_rms_mm"] / metrics["fem_displacement_rms_mm"]
                if metrics["fem_displacement_rms_mm"] > 0.0
                else float("nan")
            ),
            "relative_displacement_rmse": metrics["relative_displacement_rmse"],
            "mean_displacement_cosine": metrics["mean_displacement_cosine"],
            "area_relative_error": metrics["area_relative_error"],
            "final_step_mm": metrics["final_step_mm"],
        },
        "xpbd_model_generated": bool(all(stage3_checks.values())),
        "foundation_gate": foundation_gate(metrics, stage3_checks),
        "error_chain": error_chain_assessment(metrics),
        "note": (
            "요소 에너지는 PULSE와 같은 등방 선형 탄성이다. "
            "격자는 쐐기를 나눈 사면체이고 반복은 XPBD Gauss-Seidel이라 FEM Newton과 같지 않다. "
            "paper_accuracy_pass는 XPBD 대 FEM 수치 검증이다. "
            "FEM 대 CMR 타당성과 XPBD 대 실물 일치는 포함하지 않는다."
        ),
    }
    tag = (
        f"PATIENT_{patient_id:02d}_MODULUS_{modulus_kpa}_PRESSURE_{pressure_mmhg}"
    )
    _write_json(output / "stage3_xpbd_model_summary.json", stage3)
    _write_json(output / f"stage3_{tag}.json", stage3)

    overview = {
        "stage1": stage1,
        "stage2": stage2,
        "stage3": stage3,
        "stages_1_to_3_completed": bool(
            stage1["data_qc_pass"]
            and stage2["fem_reference_ready"]
            and stage3["xpbd_model_generated"]
        ),
    }
    _write_json(output / "stages_1_to_3_overview.json", overview)
    _write_json(output / f"overview_{tag}.json", overview)
    return overview


def main() -> None:
    parser = argparse.ArgumentParser(description="PULSE 연구 4.1~4.3 실행")
    parser.add_argument("--config", type=Path, default=Path("config.yaml"))
    parser.add_argument("--patient", type=int, default=1)
    parser.add_argument("--modulus", type=int, default=206)
    parser.add_argument("--pressure", type=int, default=20)
    args = parser.parse_args()
    overview = run_stages(
        args.config.resolve(),
        args.patient,
        args.modulus,
        args.pressure,
    )
    compact = {
        "stage1_data_qc_pass": overview["stage1"]["data_qc_pass"],
        "stage2_fem_reference_ready": overview["stage2"]["fem_reference_ready"],
        "stage3_xpbd_model_generated": overview["stage3"]["xpbd_model_generated"],
        "stage3_iterative_equilibrium_converged": overview["stage3"][
            "iterative_equilibrium_converged"
        ],
        "stage1_foundation_pass": overview["stage3"]["foundation_gate"][
            "stage1_foundation_pass"
        ],
        "stage1_complete": overview["stage3"]["foundation_gate"].get("stage1_complete"),
        "foundation_missing": overview["stage3"]["foundation_gate"]["missing"],
        "stages_1_to_3_completed": overview["stages_1_to_3_completed"],
    }
    print(json.dumps(compact, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
