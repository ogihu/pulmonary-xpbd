"""둘레 팽창 코호트의 XPBD 결과를 저널 문장으로 모은다."""

from __future__ import annotations

import json
from pathlib import Path
from statistics import median

import yaml

from .project_paths import output_folder

ANCHORS = (1, 2, 5)
PUBLISHED_CMR = {
    54: {"fem_mm2": 369.47, "cmr_mm2": 346.0, "relative": 0.067, "named": "268 kPa, 35 mmHg"},
    48: {"fem_mm2": 1015.36, "cmr_mm2": 1179.0, "relative": 0.139, "named": "268 kPa, 35 mmHg"},
    8: {"fem_mm2": 728.0, "cmr_mm2": 796.0, "relative": 0.085, "named": "조건 파일명은 없고 수축기 46, 평균 24 mmHg"},
}


def _percentile(values: list[float], fraction: float) -> float:
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    position = (len(ordered) - 1) * fraction
    low = int(position)
    high = min(low + 1, len(ordered) - 1)
    weight = position - low
    return ordered[low] * (1.0 - weight) + ordered[high] * weight


def _stats(rows: list[dict], key: str) -> dict:
    values = [float(row[key]) for row in rows if key in row and row[key] is not None]
    return {
        "n": len(values),
        "median": median(values) if values else None,
        "min": min(values) if values else None,
        "max": max(values) if values else None,
        "p25": _percentile(values, 0.25) if values else None,
        "p75": _percentile(values, 0.75) if values else None,
    }


def main() -> None:
    config_path = Path(__file__).resolve().parents[1] / "config.yaml"
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    validation = output_folder(config_path, config, "validation")
    screen = json.loads((validation / "radial_cohort_screen_60.json").read_text(encoding="utf-8"))
    anchors = {
        row["patient_id"]: row
        for row in json.loads((validation / "linear_elastic_206kPa_20mmHg.json").read_text(encoding="utf-8"))["patients"]
        if row["patient_id"] in ANCHORS
    }
    by_id = {row["patient_id"]: row for row in screen["patients"]}
    solves = dict(anchors)
    folder = validation / "radial_solves"
    for path in sorted(folder.glob("patient_*.json")):
        row = json.loads(path.read_text(encoding="utf-8"))
        solves[int(row["patient_id"])] = row
    missing = [patient_id for patient_id in screen["selected_patient_ids"] if patient_id not in solves]
    if missing:
        raise SystemExit(f"아직 풀리지 않은 환자: {missing}")
    rows = []
    for patient_id in screen["selected_patient_ids"]:
        metric = solves[patient_id]
        feature = by_id[patient_id]
        rows.append(
            {
                "patient_id": patient_id,
                "anchor": patient_id in ANCHORS,
                "group": feature.get("group"),
                "age": feature.get("age"),
                "sex": feature.get("sex"),
                "repair": feature.get("repair"),
                "fem_net_direction_fraction": feature["fem_net_direction_fraction"],
                "fem_displacement_rms_mm": feature["fem_displacement_rms_mm"],
                "bbox_diagonal_mm": feature["bbox_diagonal_mm"],
                "relative_displacement_rmse": metric.get("relative_displacement_rmse"),
                "area_relative_error": metric.get("area_relative_error"),
                "mean_displacement_cosine": metric.get("mean_displacement_cosine"),
                "displacement_ratio": metric.get("displacement_ratio"),
                "paper_accuracy_pass": bool(metric.get("paper_accuracy_pass")),
                "error": metric.get("error"),
            }
        )
    passed = [row for row in rows if row["paper_accuracy_pass"]]
    failed = [row for row in rows if not row["paper_accuracy_pass"]]
    finite = [row for row in rows if row["relative_displacement_rmse"] is not None]
    cmr_context = []
    for patient_id, published in PUBLISHED_CMR.items():
        feature = by_id[patient_id]
        metric = solves.get(patient_id)
        cmr_context.append(
            {
                "patient_id": patient_id,
                "inside_radial_screen": feature["fem_net_direction_fraction"] <= screen["net_fraction_maximum"] + 1.0e-12,
                "fem_net_direction_fraction": feature["fem_net_direction_fraction"],
                "published_fem_vs_cmr_area_relative": published["relative"],
                "published_condition": published["named"],
                "xpbd_vs_fem_at_206_20": None
                if metric is None
                else {
                    "relative_displacement_rmse": metric.get("relative_displacement_rmse"),
                    "area_relative_error": metric.get("area_relative_error"),
                    "paper_accuracy_pass": metric.get("paper_accuracy_pass"),
                },
                "note": "두 면적이 다른 단면이고 조건도 다르므로 더하지 않는다.",
            }
        )
    scale_path = validation / "patient01_linear_scale_vs_fem.json"
    scale = json.loads(scale_path.read_text(encoding="utf-8")) if scale_path.is_file() else None
    rmse_stats = _stats(finite, "relative_displacement_rmse")
    area_stats = _stats(finite, "area_relative_error")
    cosine_stats = _stats(finite, "mean_displacement_cosine")
    sentence = (
        f"206 kPa, 20 mmHg 선형 탄성에서 FEM 순방향 비율이 {screen['net_fraction_maximum']:.3f} 이하인 "
        f"{len(rows)}명을 같은 계수 1.55로 풀었다. 문턱 통과는 {len(passed)}명, 미달은 {len(failed)}명이다. "
        f"상대 변위 RMSE 중앙값은 {rmse_stats['median']:.3f}, 단면적 오차 중앙값은 {area_stats['median']:.4f}, "
        f"변위 cosine 중앙값은 {cosine_stats['median']:.3f}이다. "
        "환자 3, 4를 포함한 18명은 이 기준 밖이라 풀지 않았다. "
        "환자 01의 다른 강성·압력 14칸은 기준 변위의 선형 배율이며 문턱을 통과한 칸은 없다. "
        "이것은 실물 CMR 일치가 아니다."
    )
    report = {
        "condition": "206 kPa, 20 mmHg, linear elastic tet XPBD, energy_compliance 1.55, no per-patient retune",
        "sentence": sentence,
        "screen": {
            "rule": screen["rule"],
            "net_fraction_maximum": screen["net_fraction_maximum"],
            "selected_count": screen["selected_count"],
            "outside_count": len(screen["outside_patient_ids"]),
            "outside_patient_ids": screen["outside_patient_ids"],
            "patients_3_and_4_inside_screen": False,
        },
        "gate": {"relative_rmse_max": 0.17, "area_error_max": 0.02, "cosine_min": 0.99},
        "pass_count": len(passed),
        "fail_count": len(failed),
        "pass_patient_ids": [row["patient_id"] for row in passed],
        "fail_patient_ids": [row["patient_id"] for row in failed],
        "stats_all_solved": {
            "relative_displacement_rmse": rmse_stats,
            "area_relative_error": area_stats,
            "mean_displacement_cosine": cosine_stats,
        },
        "patient01_other_cells_passing": None
        if scale is None
        else scale.get("display_rows_passing_reference_gate"),
        "patient01_scale_constitutive": None if scale is None else scale.get("constitutive"),
        "published_cmr_context": cmr_context,
        "journal_direction": {
            "write_as": "PULSE FEM을 사면체 XPBD로 옮긴 검증. 실물 장기 논문이 아니다.",
            "cohort": "FEM 순방향 비율이 환자 5 이하인 42명. 환자 3, 4를 포함한 18명은 이 코호트 밖이며 XPBD를 풀지 않았다.",
            "claim_only_if": "문턱을 통과한 환자만 재현이라고 쓰고, 같은 코호트 안의 미달은 미달로 같이 적는다.",
            "still_leave_out": [
                "15개 강성·압력 전체를 재현이라고 쓰지 않는다.",
                "실제 박동, 환자별 강성, 환자별 카테터 압력이라고 쓰지 않는다.",
                "FEM–CMR 면적 오차와 XPBD–FEM 오차를 더하지 않는다.",
                "코호트 밖 18명을 푼 것처럼 쓰지 않는다.",
            ],
        },
        "patients": rows,
    }
    destination = validation / "journal_radial_cohort.json"
    destination.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        json.dumps(
            {
                "pass": f"{len(passed)}/{len(rows)}",
                "fail": [row["patient_id"] for row in failed],
                "rmse_median": None if not finite else round(_stats(finite, "relative_displacement_rmse")["median"], 4),
                "path": str(destination),
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
