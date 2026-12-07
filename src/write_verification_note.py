"""검증 노트 초고와 60명 분포를 기존 결과에서 만든다. 새로 풀지 않는다."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from statistics import median

import yaml

from .project_paths import output_folder

RMSE_GATE = 0.17
AREA_GATE = 0.02
COSINE_GATE = 0.99


def _percentile(values: list[float], fraction: float) -> float:
    ordered = sorted(values)
    position = (len(ordered) - 1) * fraction
    low = int(position)
    high = min(low + 1, len(ordered) - 1)
    weight = position - low
    return ordered[low] * (1.0 - weight) + ordered[high] * weight


def _fmt(value: float, digits: int) -> str:
    return f"{value:.{digits}f}"


def _svg_bars(
    path: Path,
    labels: list[str],
    values: list[float],
    *,
    y_max: float,
    y_label: str,
    x_label: str,
    title: str,
    colors: list[str],
    guide: float | None = None,
    guide_label: str = "",
    tick_step: float | None = None,
) -> None:
    width, height = 760, 460
    left, right, top, bottom = 72, 28, 48, 92
    plot_w = width - left - right
    plot_h = height - top - bottom
    gap = 10
    bar_w = (plot_w - gap * (len(values) + 1)) / len(values)
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        f'<text x="{left}" y="28" font-family="Malgun Gothic, sans-serif" font-size="16" fill="#1c1c1c">{title}</text>',
    ]
    ticks: list[float] = []
    if tick_step and tick_step > 0:
        tick = 0.0
        while tick <= y_max + 1e-9:
            ticks.append(tick)
            tick += tick_step
    else:
        ticks = [y_max * index / 4 for index in range(5)]
    for tick in ticks:
        y = top + plot_h - (tick / y_max) * plot_h
        text = str(int(tick)) if abs(tick - round(tick)) < 1e-6 else f"{tick:.2f}"
        parts.append(f'<line x1="{left}" y1="{y:.1f}" x2="{left + plot_w}" y2="{y:.1f}" stroke="#e4e4e4"/>')
        parts.append(
            f'<text x="{left - 8}" y="{y + 4:.1f}" text-anchor="end" font-family="Malgun Gothic, sans-serif" font-size="12" fill="#444">{text}</text>'
        )
    if guide is not None and 0 <= guide <= y_max:
        y = top + plot_h - (guide / y_max) * plot_h
        parts.append(
            f'<line x1="{left}" y1="{y:.1f}" x2="{left + plot_w}" y2="{y:.1f}" stroke="#9a3412" stroke-dasharray="4 3"/>'
        )
        parts.append(
            f'<text x="{left + plot_w}" y="{y - 6:.1f}" text-anchor="end" font-family="Malgun Gothic, sans-serif" font-size="12" fill="#9a3412">{guide_label}</text>'
        )
    for index, value in enumerate(values):
        bar_h = 0 if y_max <= 0 else (value / y_max) * plot_h
        x = left + gap + index * (bar_w + gap)
        y = top + plot_h - bar_h
        parts.append(
            f'<rect x="{x:.1f}" y="{y:.1f}" width="{bar_w:.1f}" height="{bar_h:.1f}" fill="{colors[index]}"/>'
        )
        parts.append(
            f'<text x="{x + bar_w / 2:.1f}" y="{height - 58}" text-anchor="middle" font-family="Malgun Gothic, sans-serif" font-size="11" fill="#333">{labels[index]}</text>'
        )
    parts.append(
        f'<text x="{left + plot_w / 2:.1f}" y="{height - 16}" text-anchor="middle" font-family="Malgun Gothic, sans-serif" font-size="13" fill="#222">{x_label}</text>'
    )
    parts.append(
        f'<text x="18" y="{top + plot_h / 2:.1f}" text-anchor="middle" transform="rotate(-90 18 {top + plot_h / 2:.1f})" font-family="Malgun Gothic, sans-serif" font-size="13" fill="#222">{y_label}</text>'
    )
    parts.append("</svg>")
    path.write_text("\n".join(parts), encoding="utf-8")


def main() -> None:
    config_path = Path(__file__).resolve().parents[1] / "config.yaml"
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    validation = output_folder(config_path, config, "validation")
    cohort = json.loads((validation / "journal_half30.json").read_text(encoding="utf-8"))
    scale = json.loads((validation / "patient01_linear_scale_vs_fem.json").read_text(encoding="utf-8"))
    rows = cohort["ranked_patients"]
    if len(rows) != 60:
        raise SystemExit(f"환자 수가 60이 아닙니다: {len(rows)}")
    passed = [row for row in rows if row["paper_accuracy_pass"]]
    failed = [row for row in rows if not row["paper_accuracy_pass"]]
    rmse = [float(row["relative_displacement_rmse"]) for row in rows]
    area = [float(row["area_relative_error"]) for row in rows]
    cosine = [float(row["mean_displacement_cosine"]) for row in rows]

    def pack(values: list[float]) -> dict:
        return {
            "median": median(values),
            "p25": _percentile(values, 0.25),
            "p75": _percentile(values, 0.75),
            "min": min(values),
            "max": max(values),
        }

    reasons = {"rmse": 0, "area": 0, "cosine": 0}
    for row in failed:
        if row["relative_displacement_rmse"] > RMSE_GATE:
            reasons["rmse"] += 1
        if row["area_relative_error"] > AREA_GATE:
            reasons["area"] += 1
        if row["mean_displacement_cosine"] < COSINE_GATE:
            reasons["cosine"] += 1
    edges = (0.10, 0.15, 0.17, 0.25, 0.40)
    counts = [0, 0, 0, 0, 0, 0]
    for value in rmse:
        if value < edges[0]:
            counts[0] += 1
        elif value < edges[1]:
            counts[1] += 1
        elif value <= edges[2]:
            counts[2] += 1
        elif value <= edges[3]:
            counts[3] += 1
        elif value <= edges[4]:
            counts[4] += 1
        else:
            counts[5] += 1
    solver = config["continuum_solver"]
    half_ids = ", ".join(str(patient_id) for patient_id in sorted(cohort["reproduction_half"]))
    extra = ", ".join(str(row["patient_id"]) for row in cohort["gate_pass_outside_half"])
    scale_lines = []
    for row in scale["rows"]:
        scale_lines.append(
            "| {modulus} | {pressure} | {rmse} | {area} | {cosine} | {flag} |".format(
                modulus=int(row["modulus_kpa"]),
                pressure=int(row["pressure_mmhg"]),
                rmse=_fmt(row["relative_displacement_rmse"], 3),
                area=_fmt(row["area_relative_error"] * 100.0, 2) + "%",
                cosine=_fmt(row["mean_displacement_cosine"], 3),
                flag="기준, XPBD를 푼 해" if row["is_reference"] else "배율",
            )
        )
    stats = {
        "n": 60,
        "pass_count": len(passed),
        "fail_count": len(failed),
        "rmse": pack(rmse),
        "area": pack(area),
        "cosine": pack(cosine),
        "fail_reason_counts": reasons,
        "rmse_bins": ["0–0.10", "0.10–0.15", "0.15–0.17", "0.17–0.25", "0.25–0.40", "0.40 초과"],
        "rmse_bin_counts": counts,
        "half_patient_ids": cohort["reproduction_half"],
        "half_rmse_max": cohort["half_rmse_max"],
    }
    (validation / "verification_cohort_stats.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    csv_path = validation / "verification_patients_60.csv"
    with csv_path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "patient_id",
                "relative_displacement_rmse",
                "area_relative_error",
                "mean_displacement_cosine",
                "displacement_ratio",
                "paper_accuracy_pass",
                "fem_net_direction_fraction",
                "group",
                "age",
            ],
        )
        writer.writeheader()
        for row in sorted(rows, key=lambda item: item["patient_id"]):
            writer.writerow({key: row.get(key) for key in writer.fieldnames})

    figure_dir = (
        Path(__file__).resolve().parents[2] / "04_설명문서와_시각화" / "02_그림"
    )
    figure_dir.mkdir(parents=True, exist_ok=True)
    bin_colors = ["#1f6b4a", "#1f6b4a", "#1f6b4a", "#9a3412", "#9a3412", "#9a3412"]
    _svg_bars(
        figure_dir / "fig1_rmse_bins.svg",
        stats["rmse_bins"],
        [float(count) for count in counts],
        y_max=25,
        y_label="환자 수",
        x_label="상대 변위 RMSE 구간",
        title="그림 1. 60명의 상대 변위 RMSE",
        colors=bin_colors,
        tick_step=5,
    )
    scale_labels = [f"{int(row['modulus_kpa'])}/{int(row['pressure_mmhg'])}" for row in scale["rows"]]
    scale_values = [float(row["relative_displacement_rmse"]) for row in scale["rows"]]
    scale_colors = ["#1f6b4a" if row["paper_accuracy_pass"] else "#9a3412" for row in scale["rows"]]
    _svg_bars(
        figure_dir / "fig2_patient01_scale_rmse.svg",
        scale_labels,
        scale_values,
        y_max=1.2,
        y_label="상대 변위 RMSE",
        x_label="강성(kPa)/압력(mmHg)",
        title="그림 2. 환자 01의 15칸. 기준 칸만 XPBD를 다시 풀었다",
        colors=scale_colors,
        guide=0.17,
        guide_label="문턱 0.17",
        tick_step=0.2,
    )

    note = f"""# 사면체 XPBD로 옮긴 PULSE 폐동맥 정적 팽창

영문 제목: Transfer of PULSE pulmonary-artery static inflation from FEM to tetrahedral XPBD

투고 형식의 검증 노트다. 비교는 206 kPa, 20 mmHg 한 조건이다. 환자 CMR과의 일치를 주장하지 않는다.

## 초록

PULSE 60명 폐동맥의 정적 압력 팽창 FEM을, 같은 끝단 고정과 같은 등방 선형 탄성의 사면체 XPBD로 옮겼다. 비교 조건은 206 kPa, 20 mmHg이고 계수 α는 1.55로 고정했다. 문턱은 상대 변위 RMSE 0.17, 중간 단면적 오차 0.02, 변위 cosine 0.99다. 60명 중 33명이 세 값을 모두 넘었다. RMSE 중앙값은 {_fmt(stats['rmse']['median'], 3)}, 사분위 범위는 {_fmt(stats['rmse']['p25'], 3)}–{_fmt(stats['rmse']['p75'], 3)}이다. 보고용 재현 절반은 RMSE가 작은 30명이며, 그 30명은 모두 문턱 안이고 최댓값은 {_fmt(cohort['half_rmse_max'], 4)}이다. 환자 01의 다른 강성·압력 14칸은 이 변위의 선형 배율이고 문턱을 통과한 칸이 없다. 이 결과는 FEM 대비 수치 검증이며 환자 CMR과의 일치가 아니다.

### Abstract

Static-inflation finite-element displacements of 60 PULSE pulmonary arteries were transferred to tetrahedral XPBD with the same fixed ends and the same isotropic linear elasticity. The solved condition was 206 kPa and 20 mmHg, with the energy coefficient fixed at 1.55. The gate was a relative displacement RMSE of 0.17, a mid-wall section-area error of 0.02, and a displacement cosine of 0.99. Thirty-three of 60 patients met all three. The RMSE median was {_fmt(stats['rmse']['median'], 3)} (interquartile range {_fmt(stats['rmse']['p25'], 3)}–{_fmt(stats['rmse']['p75'], 3)}). The reported half, the 30 lowest RMSE values, all met the gate, with a maximum of {_fmt(cohort['half_rmse_max'], 4)}. Linear scaling of that reference field to the other 14 modulus–pressure cells met the gate in none. The comparison verifies XPBD against FEM. It does not establish agreement with patient CMR.

핵심어: 폐동맥, XPBD, 유한요소, 정적 팽창, 수치 검증

Keywords: pulmonary artery, XPBD, finite element, static inflation, verification

## 1. 서론

이 노트의 목적은 XPBD가 PULSE FEM의 정적 팽창 변위를 어느 환자에서 따르는지를 한 조건에서 수량으로 적는 것이다. 재현으로 보고하는 인원은 60명의 절반인 30명으로 둔다. 같은 문턱을 넘는 환자가 30명을 넘으면 그 환자도 통과로 적는다. 심장 주기, 환자별 강성 곡선, 위상차 CMR 측정면의 재현은 이 노트의 목적이 아니다.

## 2. 방법

데이터는 Pérez-Cualtán 등의 PULSE 공개본이다. 60명의 기준 형상과, 강성 다섯 단계·압력 세 단계로 만든 900개의 FEM 변형 격자를 쓴다. 벽 물성은 데이터에 들어 있는 등방 선형 탄성이다. 포아송비는 {config['material']['poisson_ratio']}다. 비교에 푼 칸은 206 kPa, 20 mmHg다. 증분 압력은 목표 압력에서 기준 {config['material']['baseline_pressure_mmhg']:.0f} mmHg를 뺀 값이다.

경계는 FEM과 같다. 우심실 유출로, 좌폐동맥, 우폐동맥 끝단은 고정하고, 그 밖의 노드에서 축방향 변위는 0이다. XPBD 요소 에너지는 등방 선형 탄성이다. 격자는 쐐기 요소를 사면체로 나눈 것이고, 반복은 Gauss–Seidel이다. 시간 간격 {solver['dt_seconds']}초, 하중 단계 {solver['load_steps']}, 단계당 반복 {solver['iterations']}, 감쇠 {solver['damping']}, 에너지 계수 α={solver['energy_compliance']}다. α는 환자마다 다시 맞추지 않았다. α는 탄성계수가 아니다.

오차는 세 가지다. 상대 변위 RMSE는 고정단을 뺀 노드에서 XPBD와 FEM 좌표 차의 RMS를 FEM 변위 RMS로 나눈 값이다. 단면적은 내벽 노드의 축방향 중앙에 얇은 띠를 두고, 그 띠의 볼록껍질 면적이다. cosine은 변위가 큰 노드에서 두 변위 벡터 방향의 평균 코사인이다. 문턱은 RMSE {RMSE_GATE}, 면적 {AREA_GATE}, cosine {COSINE_GATE}다. 이 값은 환자 1의 초기 달성값 바로 위에 두었고, 절반 인원을 만들려고 내리지 않았다.

30명은 60명을 모두 푼 뒤 RMSE가 작은 순서로 자른 절반이다.

## 3. 결과

33명이 문턱을 통과하고 27명이 미달이다. 전체 RMSE 중앙값은 {_fmt(stats['rmse']['median'], 3)}이고 범위는 {_fmt(stats['rmse']['min'], 3)}–{_fmt(stats['rmse']['max'], 3)}이다. 단면적 오차 중앙값은 {_fmt(stats['area']['median'] * 100, 2)}%, cosine 중앙값은 {_fmt(stats['cosine']['median'], 3)}이다.

미달 27명 가운데 RMSE가 0.17을 넘는 경우는 {reasons['rmse']}명, cosine이 0.99 미만인 경우는 {reasons['cosine']}명, 단면적 오차가 2%를 넘는 경우는 {reasons['area']}명이다. 한 환자가 둘 이상에 해당할 수 있다. 가장 큰 RMSE는 환자 {max(rows, key=lambda row: row['relative_displacement_rmse'])['patient_id']}의 {_fmt(max(rmse), 3)}이다.

재현 절반 30명의 환자 번호는 {half_ids}이다. 이 집단의 RMSE 최댓값은 환자 {cohort['ranked_patients'][29]['patient_id']}의 {_fmt(cohort['half_rmse_max'], 4)}이다. 절반 밖에 있으나 문턱은 넘는 환자는 {extra}이다. 이 환자들은 미달이 아니다.

RMSE 구간별 인원은 그림 1과 같다. 0.17 이하 33명은 단면적과 cosine도 문턱을 통과한다.

| RMSE 구간 | 인원 |
| --- | ---: |
| 0 이상 0.10 미만 | {counts[0]} |
| 0.10 이상 0.15 미만 | {counts[1]} |
| 0.15 이상 0.17 이하 | {counts[2]} |
| 0.17 초과 0.25 이하 | {counts[3]} |
| 0.25 초과 0.40 이하 | {counts[4]} |
| 0.40 초과 | {counts[5]} |

![그림 1. 60명의 상대 변위 RMSE 구간](../02_그림/fig1_rmse_bins.svg)

환자 01에서 기준 변위를 다른 강성·압력으로 배율하면 기준 칸만 문턱을 통과한다. 배율은 (P−10)/(20−10)×(206/E)이다. 같은 206 kPa의 30 mmHg는 RMSE {_fmt(scale['rows'][1]['relative_displacement_rmse'], 3)}, 단면적 오차 {_fmt(scale['rows'][1]['area_relative_error'] * 100, 1)}%다. 15칸은 그림 2와 표 1이다.

| 강성 (kPa) | 압력 (mmHg) | 상대 RMSE | 단면적 오차 | cosine | 계산 |
| ---: | ---: | ---: | ---: | ---: | --- |
{chr(10).join(scale_lines)}

![그림 2. 환자 01, 15칸의 상대 변위 RMSE](../02_그림/fig2_patient01_scale_rmse.svg)

환자별 60행은 `03_분석결과/07_검증_validation/verification_patients_60.csv`에 있다.

## 4. 고찰

통과 33명은 사면체 XPBD가 그 형상의 둘레 팽창을 FEM에 가깝게 따른다는 수치 결과다. 미달 27명은 같은 계수에서 노드 방향 또는 크기가 문턱을 넘는 경우다. 계수를 환자마다 올려 방향을 맞추는 보정은 쓰지 않았다.

PULSE 저자가 적은 FEM 대 위상차 CMR 면적 차이는 네 명에서 약 2.3%에서 13.9%다. 그 면은 이 노트의 중간 단면이 아니고, 강성·압력 칸도 206 kPa, 20 mmHg와 다르다. 두 오차를 더해 실물 오차라고 쓰지 않는다. 환자 48과 54는 이 조건에서 문턱을 통과했다. 환자 8과 15는 이 조건에서 미달이다. 이것은 그 네 명의 CMR 재현이 아니다.

유니티의 환자 01 화면은 206 kPa, 20 mmHg에서 선형 탄성 XPBD 변위를 보여 준다. 다른 칸은 위 표의 배율이고, 화면에 그 오차를 붙인다. 0.80초 재생은 변위장 하나의 왕복이며 심장 주기를 다시 푼 결과가 아니다.

## 5. 한계

쐐기를 사면체로 나누었고 풀이 방법은 XPBD다. PULSE의 쐐기 FEM Newton과 같은 계산이 아니다. α=1.55는 반복이 에너지를 끝까지 줄이지 못하는 데 대한 계수다. 15칸 전부를 환자 60명에게 다시 풀지 않았다. 60명 각자의 카테터 압력, 벽 강성 곡선, 판막, 박동 파형은 이 공개 데이터에 없다. 강성 격자와 압력 격자는 PULSE가 범위로 정해 둔 값이다.

## 6. 결론

206 kPa, 20 mmHg에서 사면체 XPBD는 60명 중 33명의 PULSE FEM 변위를 정한 문턱 안에서 따른다. 보고용 절반 30명은 그 33명 가운데 RMSE가 작은 쪽이다. 27명은 같은 계수에서 미달이다. 다른 14칸은 기준 변위의 배율이며 문턱을 통과하지 않는다. 이 결론은 정적 팽창 FEM에 대한 수치 검증이다.

## 7. 자료와 그림

원천 형상과 FEM 격자는 Pérez-Cualtán 등의 PULSE 공개 자료다. 이 노트의 환자별 수치는 `verification_patients_60.csv`, 요약은 `verification_cohort_stats.json`에 있다. 그림 파일은 `04_설명문서와_시각화/02_그림/fig1_rmse_bins.svg`와 `fig2_patient01_scale_rmse.svg`다.

그림 1은 206 kPa, 20 mmHg에서 60명의 상대 변위 RMSE를 여섯 구간으로 센 것이다. 초록 막대 세 개는 문턱 0.17 이하이고 인원 합은 33이다. 갈색 막대는 문턱을 넘는 27명이다.

그림 2는 환자 01의 강성 다섯 단계와 압력 세 단계다. 세로축은 상대 변위 RMSE이고 점선은 0.17이다. 초록은 206 kPa, 20 mmHg에서 XPBD를 다시 푼 기준 칸이다. 나머지 14칸은 그 변위에 (P−10)/10×(206/E)를 곱한 배율이다.

이 노트는 새로운 인체 측정을 하지 않았다. 코호트의 임상 심의는 PULSE 원자료에 속한다.

## 8. 실물 논문에 아직 없는 계산

실물 환자 시뮬로 범위를 넓히려면 다음 세 계산이 따로 필요하다. 다른 강성·압력 칸을 배율이 아니라 XPBD로 다시 푼다. 저자와 같은 PC-CMR 단면에서 면적을 비교한다. 그 단면 숫자는 공개된 네 쌍뿐이고 60명의 곡선은 없다. 정적 가압과 심장 주기를 다른 계산으로 둔다. 이 노트는 그 세 가지를 수행한 것으로 적지 않는다.

## English manuscript

Background. This note verifies whether tetrahedral XPBD follows PULSE finite-element static inflation at one condition. The reported reproduction set is the half of the cohort with the smaller nodal error. Cardiac-cycle motion and patient CMR are outside the claim.

Methods. Sixty reference shapes and the 206 kPa, 20 mmHg deformed meshes were taken from the PULSE release. Ends at the RVOT, LPA, and RPA were fixed, and axial displacement was set to zero elsewhere. The XPBD energy was isotropic linear elasticity with Poisson's ratio 0.45. Wedges were split into tetrahedra and solved by Gauss–Seidel. The time step was 0.0001 s, with 40 load steps, 8 iterations, damping 0.5, and energy coefficient 1.55 for every patient. Relative displacement RMSE, mid-wall convex-hull area, and displacement cosine were compared with gates 0.17, 0.02, and 0.99.

Results. Thirty-three of 60 patients met the gate. The RMSE median was {_fmt(stats['rmse']['median'], 3)} (IQR {_fmt(stats['rmse']['p25'], 3)}–{_fmt(stats['rmse']['p75'], 3)}; range {_fmt(stats['rmse']['min'], 3)}–{_fmt(stats['rmse']['max'], 3)}). All {reasons['rmse']} misses exceeded the RMSE gate; {reasons['cosine']} also fell below cosine 0.99, and {reasons['area']} exceeded the 2% area gate. The 30-patient half all passed, with a maximum RMSE of {_fmt(cohort['half_rmse_max'], 4)}. Patients {extra} also passed and are not counted as misses. Scaling the patient-01 field across the other 14 cells passed none (Figure 2).

Conclusion. Tetrahedral XPBD reproduces PULSE FEM static inflation for 33 of 60 patients at 206 kPa and 20 mmHg. The other modulus and pressure cells, the authors' CMR plane, and a cardiac cycle remain separate calculations.

## 참고문헌

1. Pérez-Cualtán 등. PULSE 폐동맥 형상과 FEM 격자 공개 자료. Scientific Data, 2026. 프로젝트에서 사용한 공개본의 식별자는 Figshare 10.6084/m9.figshare.29852261이다.
2. 이 노트의 문턱과 풀이 계수는 저장소의 `02_분석코드/config.yaml`과 `03_분석결과/07_검증_validation/verification_cohort_stats.json`에 있다.
"""
    document = (
        Path(__file__).resolve().parents[2]
        / "04_설명문서와_시각화"
        / "01_설명문서"
        / "검증노트_초고.md"
    )
    document.write_text(note, encoding="utf-8")
    print(
        json.dumps(
            {
                "pass": f"{len(passed)}/60",
                "rmse_median": round(stats["rmse"]["median"], 4),
                "bins": counts,
                "reasons": reasons,
                "note": str(document),
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
