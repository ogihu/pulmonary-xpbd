from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path

import yaml

from .calibrate import settings_from_config
from .continuum_xpbd import continuum_kwargs, run_continuum_xpbd
from .evaluate import evaluate_result, foundation_gate
from .project_paths import dataset_root, output_folder
from .run_stages_1_to_3 import run_stages
from .vtk_loader import build_xpbd_mesh, grid_points_m, read_unstructured_grid, result_path

MODULI = (206, 268, 350, 680, 1640)
PATIENT = 1


def _probe(config_path: Path, pressure: int = 20) -> list[dict]:
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    root = dataset_root(config_path, config)
    mesh = build_xpbd_mesh(root, PATIENT)
    settings = replace(
        settings_from_config(config, "continuum_solver"),
        steps=90,
    )
    kwargs = continuum_kwargs(config)
    kwargs["load_steps"] = 25
    rows = []
    for modulus in (680, 1640):
        fem_points = grid_points_m(
            read_unstructured_grid(result_path(root, PATIENT, modulus, pressure))
        )
        result = run_continuum_xpbd(mesh, modulus, pressure, settings, **kwargs)
        metrics = evaluate_result(mesh, fem_points, result)
        gate = foundation_gate(
            metrics,
            {
                "finite_coordinates": True,
                "fixed_nodes_unchanged": True,
                "no_inverted_tetrahedra": result.inverted_tets == 0,
                "positive_minimum_jacobian": result.minimum_jacobian > 0.0,
            },
        )
        row = {
            "modulus_kpa": modulus,
            "xpbd_rms_mm": metrics["xpbd_displacement_rms_mm"],
            "fem_rms_mm": metrics["fem_displacement_rms_mm"],
            "ratio": gate["displacement_ratio"],
            "cosine": metrics["mean_displacement_cosine"],
            "final_step_mm": metrics["final_step_mm"],
            "inverted_tets": result.inverted_tets,
            "elapsed_seconds": result.elapsed_seconds,
            "stage1_foundation_pass": gate["stage1_foundation_pass"],
            "missing": gate["missing"],
        }
        rows.append(row)
        print(json.dumps(row, ensure_ascii=False))
    return rows


def _case_row(stage3: dict, modulus: int) -> dict:
    gate = stage3["foundation_gate"]
    foundation = stage3["foundation"]
    return {
        "modulus_kpa": modulus,
        "ratio": gate["displacement_ratio"],
        "cosine": foundation["mean_displacement_cosine"],
        "final_step_mm": foundation["final_step_mm"],
        "structure_pass": gate["structure_pass"],
        "magnitude_pass": gate["magnitude_pass"],
        "direction_pass": gate["direction_pass"],
        "equilibrium_pass": gate["equilibrium_pass"],
        "stage1_foundation_pass": gate["stage1_foundation_pass"],
        "stage1_complete": gate.get("stage1_complete"),
        "missing": gate["missing"],
        "elapsed_seconds": stage3.get("elapsed_seconds"),
    }


def _write_summary(config_path: Path, pressure: int = 20, extra_rows: list[dict] | None = None) -> dict:
    output = output_folder(
        config_path, yaml.safe_load(config_path.read_text(encoding="utf-8")), "stages"
    )
    folder = output / f"patient_{PATIENT:02d}"
    by_modulus = {}
    if extra_rows:
        for row in extra_rows:
            by_modulus[int(row["modulus_kpa"])] = row
    for modulus in MODULI:
        path = folder / f"stage3_PATIENT_{PATIENT:02d}_MODULUS_{modulus}_PRESSURE_{pressure}.json"
        if path.exists():
            by_modulus[modulus] = _case_row(json.loads(path.read_text(encoding="utf-8")), modulus)
    rows = [by_modulus[modulus] for modulus in MODULI if modulus in by_modulus]
    passed = [row["modulus_kpa"] for row in rows if row["stage1_foundation_pass"]]
    summary = {
        "patient_id": PATIENT,
        "pressure_mmhg": pressure,
        "passed_moduli_kpa": passed,
        "all_five_foundation_pass": passed == list(MODULI),
        "equilibrium_all_pass": bool(rows) and all(row["equilibrium_pass"] for row in rows),
        "stage1_complete_all": bool(rows) and all(row.get("stage1_complete") for row in rows),
        "cases": rows,
        "note": (
            "물리 1단계 완료는 격자 구조·변위 규모(0.5~1.5배)·방향(cosine≥0.70)·평형"
            "(수렴 또는 최종 스텝 ≤ 0.02 mm)이다. "
            "680·1640 kPa는 GS 반복 부족을 보완하는 기준형상 복원 제약을 쓴다."
        ),
    }
    destination = folder / f"stage1_foundation_{pressure}mmHg.json"
    destination.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        json.dumps(
            {
                "wrote": str(destination),
                "all_five_foundation_pass": summary["all_five_foundation_pass"],
                "stage1_complete_all": summary["stage1_complete_all"],
            },
            ensure_ascii=False,
        )
    )
    return summary


def _full(config_path: Path, moduli: tuple[int, ...] = MODULI, pressure: int = 20) -> dict:
    for modulus in moduli:
        overview = run_stages(config_path, PATIENT, modulus, pressure)
        row = _case_row(overview["stage3"], modulus)
        print(json.dumps(row, ensure_ascii=False))
    return _write_summary(config_path, pressure)


def main() -> None:
    parser = argparse.ArgumentParser(description="물리 1단계 기초: 환자 01, 20 mmHg, 강성 5종")
    parser.add_argument("--config", type=Path, default=Path("config.yaml"))
    parser.add_argument("--probe", action="store_true", help="고강성만 짧은 스텝으로 확인")
    parser.add_argument("--summary-only", action="store_true", help="기존 JSON만 모아 요약")
    parser.add_argument("--moduli", default="", help="쉼표로 구분한 강성. 비우면 5종 전부")
    parser.add_argument("--pressure", type=int, default=20, help="20, 30, 35")
    args = parser.parse_args()
    config_path = args.config.resolve()
    if args.probe:
        _probe(config_path, args.pressure)
    elif args.summary_only:
        _write_summary(config_path, args.pressure)
    else:
        moduli = (
            tuple(int(value) for value in args.moduli.split(",") if value.strip())
            if args.moduli.strip()
            else MODULI
        )
        _full(config_path, moduli, args.pressure)


if __name__ == "__main__":
    main()
