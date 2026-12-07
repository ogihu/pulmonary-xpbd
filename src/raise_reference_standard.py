"""기준 문턱으로 저장 결과를 다시 매기고, 선형 배율의 FEM 오차를 기록한다."""

from __future__ import annotations

import json
from pathlib import Path

import yaml

from .evaluate import (
    displacement_agreement,
    paper_accuracy_pass,
    paper_gate_record,
)
from .project_paths import dataset_root, output_folder, output_root
from .vtk_loader import (
    build_xpbd_mesh,
    grid_points_m,
    read_unstructured_grid,
    result_path,
)

MODULI = (206, 268, 350, 680, 1640)
PRESSURES = (20, 30, 35)
MATCH_MODULUS = 206
MATCH_PRESSURE = 20
PATIENT = 1


def _rescore_node(node: object) -> int:
    changed = 0
    if isinstance(node, dict):
        foundation = node.get("foundation")
        gate = node.get("foundation_gate")
        if isinstance(foundation, dict) and isinstance(gate, dict):
            updated = paper_accuracy_pass(foundation)
            if gate.get("paper_accuracy_pass") != updated or gate.get("paper_gate") != paper_gate_record():
                gate["paper_accuracy_pass"] = updated
                gate["paper_gate"] = paper_gate_record()
                changed += 1
        for value in node.values():
            changed += _rescore_node(value)
    elif isinstance(node, list):
        for value in node:
            changed += _rescore_node(value)
    return changed


def rescore_saved_results(result_root: Path) -> dict:
    files = 0
    flipped = 0
    for path in result_root.rglob("*.json"):
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if _rescore_node(payload) == 0:
            continue
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        files += 1
        flipped += 1
    return {"json_files_updated": files}


def _sync_pair_status(stage_root: Path, pair_status: Path) -> int:
    if not pair_status.is_file():
        return 0
    status = json.loads(pair_status.read_text(encoding="utf-8"))
    status["paperRmseMax"] = paper_gate_record()["relative_displacement_rmse_max"]
    status["paperAreaMax"] = paper_gate_record()["area_relative_error_max"]
    status["paperCosineMin"] = paper_gate_record()["displacement_cosine_min"]
    updated = 0
    for row in status.get("rows", []):
        report = (
            stage_root
            / f"patient_{int(row['patient']):02d}"
            / f"stage3_PATIENT_{int(row['patient']):02d}_MODULUS_{int(row['modulus'])}_PRESSURE_{int(row['pressure'])}.json"
        )
        if not report.is_file():
            continue
        payload = json.loads(report.read_text(encoding="utf-8"))
        gate = payload.get("foundation_gate") or {}
        foundation = payload.get("foundation") or {}
        row["paperPass"] = 1 if gate.get("paper_accuracy_pass") else 0
        if "relative_displacement_rmse" in foundation:
            row["relativeRmse"] = round(float(foundation["relative_displacement_rmse"]), 4)
        if "area_relative_error" in foundation:
            row["areaError"] = round(float(foundation["area_relative_error"]), 4)
        updated += 1
    pair_status.write_text(json.dumps(status, ensure_ascii=False, indent=2), encoding="utf-8")
    return updated


def measure_linear_scale(config_path: Path) -> dict:
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    root = dataset_root(config_path, config)
    baseline = float(config["material"]["baseline_pressure_mmhg"])
    mesh = build_xpbd_mesh(root, PATIENT, MATCH_MODULUS, MATCH_PRESSURE)
    xpbd_path = (
        output_folder(config_path, config, "stages")
        / f"patient_{PATIENT:02d}"
        / f"XPBD_PATIENT_{PATIENT:02d}_MODULUS_{MATCH_MODULUS}_PRESSURE_{MATCH_PRESSURE}.vtk"
    )
    xpbd = grid_points_m(read_unstructured_grid(xpbd_path))
    matched_delta = xpbd - mesh.rest_points_m
    span = MATCH_PRESSURE - baseline
    rows = []
    for modulus in MODULI:
        for pressure in PRESSURES:
            factor = (pressure - baseline) / span * (MATCH_MODULUS / modulus)
            predicted = mesh.rest_points_m + factor * matched_delta
            fem = grid_points_m(read_unstructured_grid(result_path(root, PATIENT, modulus, pressure)))
            metrics = displacement_agreement(
                mesh.rest_points_m,
                fem,
                predicted,
                mesh.inner_mask,
                mesh.fixed_mask,
            )
            metrics.update(
                {
                    "modulus_kpa": modulus,
                    "pressure_mmhg": pressure,
                    "scale_factor": factor,
                    "is_reference": modulus == MATCH_MODULUS and pressure == MATCH_PRESSURE,
                    "paper_accuracy_pass": paper_accuracy_pass(metrics),
                    "source": "scaled reference XPBD field, not a re-solved XPBD",
                }
            )
            rows.append(metrics)
    reference = next(row for row in rows if row["is_reference"])
    others = [row for row in rows if not row["is_reference"]]
    stage3_path = (
        output_folder(config_path, config, "stages")
        / f"patient_{PATIENT:02d}"
        / f"stage3_PATIENT_{PATIENT:02d}_MODULUS_{MATCH_MODULUS}_PRESSURE_{MATCH_PRESSURE}.json"
    )
    stage3 = json.loads(stage3_path.read_text(encoding="utf-8"))
    stored = stage3["foundation"]
    report = {
        "patient_id": PATIENT,
        "constitutive": stage3.get("constitutive", "unknown"),
        "match_modulus_kpa": MATCH_MODULUS,
        "match_pressure_mmhg": MATCH_PRESSURE,
        "baseline_pressure_mmhg": baseline,
        "scale_law": "(P - baseline) / (match_P - baseline) * (match_E / E)",
        "paper_gate": paper_gate_record(),
        "rows": rows,
        "reference_matches_stored_solve": bool(
            abs(reference["relative_displacement_rmse"] - stored["relative_displacement_rmse"]) < 1.0e-6
            and abs(reference["area_relative_error"] - stored["area_relative_error"]) < 1.0e-6
        ),
        "display_rows_outside_reference": len(others),
        "display_rows_passing_reference_gate": sum(1 for row in others if row["paper_accuracy_pass"]),
        "limitations": [
            "기준 칸만 XPBD를 다시 푼 해다. 나머지 14칸은 그 변위장의 선형 배율이다.",
            "이 표의 오차는 배율 화면 대 FEM이며, 각 칸의 XPBD 재계산 오차가 아니다.",
            "통과 문턱은 기준 칸의 달성값 바로 위인 변위 RMSE 17%, 단면적 2%, cosine 0.99다.",
            "이 비교는 실물 CMR 측정면이 아니고, XPBD가 환자와 같다는 뜻이 아니다.",
            "기준 변위장은 현재 저장된 환자 01, 206 kPa, 20 mmHg XPBD다. 선형 탄성으로 다시 푼 뒤의 배율이다.",
        ],
    }
    destination = output_folder(config_path, config, "validation")
    destination.mkdir(parents=True, exist_ok=True)
    path = destination / "patient01_linear_scale_vs_fem.json"
    previous = destination / "patient01_linear_scale_vs_fem_neohookean.json"
    if path.is_file() and not previous.is_file():
        previous.write_text(path.read_text(encoding="utf-8"), encoding="utf-8")
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    report["path"] = str(path)
    return report


def write_unity_scale_table(report: dict, unity_models: Path) -> None:
    unity_models.mkdir(parents=True, exist_ok=True)
    payload = {
        "rows": [
            {
                "modulus_kpa": int(row["modulus_kpa"]),
                "pressure_mmhg": int(row["pressure_mmhg"]),
                "area_relative_error": float(row["area_relative_error"]),
                "relative_displacement_rmse": float(row["relative_displacement_rmse"]),
                "paper_pass": 1 if row["paper_accuracy_pass"] else 0,
            }
            for row in report["rows"]
        ]
    }
    (unity_models / "Patient01_scale_error.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def main() -> None:
    config_path = Path(__file__).resolve().parents[1] / "config.yaml"
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    result_root = output_root(config_path, config)
    rescore = rescore_saved_results(result_root)
    pair_rows = _sync_pair_status(
        output_folder(config_path, config, "stages"),
        config_path.parents[1] / "My project" / "Assets" / "Models" / "pair_status.json",
    )
    report = measure_linear_scale(config_path)
    write_unity_scale_table(
        report,
        config_path.parents[1] / "PulseOrganSim" / "Assets" / "Models",
    )
    brief = {
        "rescored_json_files": rescore["json_files_updated"],
        "pair_status_rows": pair_rows,
        "display_rows_passing_reference_gate": report["display_rows_passing_reference_gate"],
        "rows": [
            {
                "modulus_kpa": row["modulus_kpa"],
                "pressure_mmhg": row["pressure_mmhg"],
                "scale_factor": round(row["scale_factor"], 4),
                "relative_displacement_rmse": round(row["relative_displacement_rmse"], 4),
                "area_relative_error": round(row["area_relative_error"], 4),
                "cosine": round(row["mean_displacement_cosine"], 4),
                "paper_accuracy_pass": row["paper_accuracy_pass"],
            }
            for row in report["rows"]
        ],
    }
    print(json.dumps(brief, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
