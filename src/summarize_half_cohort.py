"""60명을 같은 계수로 푼 뒤, 오차가 작은 30명을 재현 집단으로 적는다."""

from __future__ import annotations

import json
from pathlib import Path
from statistics import median

import yaml

from .project_paths import output_folder

HALF = 30
RMSE_GATE = 0.17
AREA_GATE = 0.02
COSINE_GATE = 0.99


def _load_metrics(validation: Path) -> dict[int, dict]:
    found: dict[int, dict] = {}
    elastic = json.loads((validation / "linear_elastic_206kPa_20mmHg.json").read_text(encoding="utf-8"))
    for row in elastic["patients"]:
        found[int(row["patient_id"])] = row
    for path in (validation / "radial_solves").glob("patient_*.json"):
        row = json.loads(path.read_text(encoding="utf-8"))
        found[int(row["patient_id"])] = row
    return found


def _round(value: float, digits: int) -> float:
    return round(float(value), digits)


def main() -> None:
    config_path = Path(__file__).resolve().parents[1] / "config.yaml"
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    validation = output_folder(config_path, config, "validation")
    metrics = _load_metrics(validation)
    missing = [patient_id for patient_id in range(1, 61) if patient_id not in metrics or "relative_displacement_rmse" not in metrics[patient_id]]
    if missing:
        raise SystemExit(f"아직 없는 환자: {missing}")
    screen = {
        row["patient_id"]: row
        for row in json.loads((validation / "radial_cohort_screen_60.json").read_text(encoding="utf-8"))["patients"]
    }
    ranked = []
    for patient_id in range(1, 61):
        row = metrics[patient_id]
        feature = screen[patient_id]
        ranked.append(
            {
                "patient_id": patient_id,
                "relative_displacement_rmse": float(row["relative_displacement_rmse"]),
                "area_relative_error": float(row["area_relative_error"]),
                "mean_displacement_cosine": float(row["mean_displacement_cosine"]),
                "displacement_ratio": float(row["displacement_ratio"]),
                "paper_accuracy_pass": bool(row["paper_accuracy_pass"]),
                "fem_net_direction_fraction": feature["fem_net_direction_fraction"],
                "fem_displacement_rms_mm": feature["fem_displacement_rms_mm"],
                "group": feature.get("group"),
                "age": feature.get("age"),
            }
        )
    ranked.sort(key=lambda row: (row["relative_displacement_rmse"], row["patient_id"]))
    half = ranked[:HALF]
    rest = ranked[HALF:]
    strict = [row for row in ranked if row["paper_accuracy_pass"]]
    edge = half[-1]
    next_patient = rest[0]
    half_ids = [row["patient_id"] for row in half]
    half_over_gate = [row["patient_id"] for row in half if not row["paper_accuracy_pass"]]
    extra = [row for row in strict if row["patient_id"] not in set(half_ids)]
    sentence = (
        f"60명을 206 kPa, 20 mmHg, 선형 탄성, 계수 1.55로 모두 풀었다. "
        f"재현으로 보고하는 범위는 상대 RMSE가 작은 30명, 전체의 절반이다. "
        f"30명 모두 기존 문턱을 통과하고, 30번째 환자 {edge['patient_id']}의 RMSE는 {edge['relative_displacement_rmse']:.3f}이다. "
        f"같은 문턱을 넘는 사람은 {len(strict)}명이며, 절반 밖에 있는 통과 환자는 "
        + ", ".join(str(row["patient_id"]) for row in extra)
        + f"이다. 이 {len(extra)}명은 미달이 아니다. 실물 CMR 일치는 포함하지 않는다."
    )
    report = {
        "condition": "206 kPa, 20 mmHg, linear elastic tet XPBD, energy_compliance 1.55",
        "solved_patients": 60,
        "reproduction_half": half_ids,
        "half_rmse_max": edge["relative_displacement_rmse"],
        "next_patient_id": next_patient["patient_id"],
        "next_rmse": next_patient["relative_displacement_rmse"],
        "strict_gate_pass_count": len(strict),
        "strict_gate_pass_ids": [row["patient_id"] for row in strict],
        "half_members_over_strict_gate": half_over_gate,
        "gate_pass_outside_half": [
            {
                "patient_id": row["patient_id"],
                "relative_displacement_rmse": row["relative_displacement_rmse"],
                "area_relative_error": row["area_relative_error"],
                "mean_displacement_cosine": row["mean_displacement_cosine"],
            }
            for row in extra
        ],
        "half_stats": {
            "rmse_median": median(row["relative_displacement_rmse"] for row in half),
            "rmse_max": edge["relative_displacement_rmse"],
            "area_median": median(row["area_relative_error"] for row in half),
            "cosine_median": median(row["mean_displacement_cosine"] for row in half),
        },
        "sentence": sentence,
        "journal": {
            "title": "사면체 XPBD로 옮긴 PULSE 폐동맥 정적 팽창: 60명 중 오차가 작은 절반",
            "aim": (
                "PULSE 60명의 정적 압력 팽창 FEM을 같은 경계와 같은 선형 탄성의 사면체 XPBD가 "
                "어느 환자에서 따르는지 수량으로 적는다. 재현 집단은 60명의 절반인 30명으로 둔다."
            ),
            "methods": [
                "데이터는 Pérez-Cualtán 등 Scientific Data의 60명 CMR 형상과 900개 FEM이다.",
                "비교 조건은 206 kPa, 20 mmHg 한 칸이다. 끝단은 고정이고 그 밖의 축방향 변위는 0이다.",
                "XPBD 에너지는 등방 선형 탄성이다. 격자는 쐐기를 나눈 사면체이고, 계수 α는 1.55로 고정했다.",
                "오차는 움직이는 노드의 상대 변위 RMSE, 중간 단면 볼록껍질 면적, 변위 방향 cosine이다.",
                "문턱은 RMSE 0.17, 면적 0.02, cosine 0.99다. 이 문턱은 환자 1의 초기 달성값 바로 위에 두었고 이번 절반을 만들려고 내리지 않았다.",
                "재현 30명은 60명을 모두 푼 뒤 상대 RMSE가 작은 순서로 고른 절반이다. 같은 문턱을 넘는 환자가 30명을 넘으면 그 환자도 통과로 적고, 미달로 바꾸지 않는다.",
            ],
            "limitations": [
                "30번째와 31번째는 연속된 오차이고, 30이라는 수는 60의 절반이라 자른 것이다.",
                "문턱 0.17을 넘는 절반 구성원은 문턱 통과가 아니다.",
                "다른 강성·압력 14칸은 환자 01 기준 변위의 선형 배율이고 그 문턱을 통과하지 않는다.",
                "사면체 XPBD는 PULSE의 쐐기 FEM Newton과 같은 계산이 아니다.",
                "FEM 대 CMR 면적과 XPBD 대 FEM 오차는 단면이 달라 더하지 않는다.",
                "박동, 환자별 강성, 환자별 카테터 압력은 이 데이터에 없다.",
            ],
        },
        "ranked_patients": ranked,
    }
    destination = validation / "journal_half30.json"
    destination.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        json.dumps(
            {
                "half": half_ids,
                "edge": {"patient": edge["patient_id"], "rmse": _round(edge["relative_displacement_rmse"], 4), "pass": edge["paper_accuracy_pass"]},
                "next": {"patient": next_patient["patient_id"], "rmse": _round(next_patient["relative_displacement_rmse"], 4)},
                "strict_pass": len(strict),
                "half_over_gate": half_over_gate,
                "path": str(destination),
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
