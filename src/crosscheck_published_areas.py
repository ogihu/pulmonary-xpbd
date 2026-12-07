"""PULSE 논문이 공개한 4명 단면적과 로컬 FEM·기준 형상을 대조한다.

논문 숫자는 PC-CMR 측정면이고, 여기 면적은 z 중앙 내부면 slab의 convex hull이다.
두 값이 같으면 측정면이 우연히 겹친 것이고, 다르면 그 차이를 결과로 남긴다.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import yaml

from .evaluate import PULSE_FEM_CMR_AREA, approximate_mid_section_area
from .project_paths import dataset_root, output_folder
from .vtk_loader import (
    build_xpbd_mesh,
    grid_points_m,
    read_unstructured_grid,
    result_path,
)

MODULI_KPA = (206, 268, 350, 680, 1640)
PRESSURES_MMHG = (20, 30, 35)
# Scientific Data 2026가 파일명을 명시한 조건. 15·08은 본문이 강성을 특정하지 않는다.
NAMED_CONDITIONS = {54: (268, 35), 48: (268, 35)}


def _closest(rows: list[dict], target_mm2: float) -> dict:
    finite = [row for row in rows if np.isfinite(row["area_mm2"])]
    return min(finite, key=lambda row: abs(row["area_mm2"] - target_mm2))


def crosscheck(config_path: Path) -> dict:
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    root = dataset_root(config_path, config)
    cases = []
    for patient_id, (paper_fem_mm2, paper_cmr_mm2, paper_relative) in PULSE_FEM_CMR_AREA.items():
        mesh = build_xpbd_mesh(root, patient_id)
        rest_area_mm2 = approximate_mid_section_area(mesh.rest_points_m, mesh.inner_mask) * 1.0e6
        rows = []
        for modulus in MODULI_KPA:
            for pressure in PRESSURES_MMHG:
                grid = read_unstructured_grid(result_path(root, patient_id, modulus, pressure))
                points = grid_points_m(grid)
                area_mm2 = approximate_mid_section_area(points, mesh.inner_mask) * 1.0e6
                rows.append(
                    {
                        "modulus_kpa": modulus,
                        "pressure_mmhg": pressure,
                        "area_mm2": float(area_mm2),
                        "relative_to_paper_fem": (
                            abs(area_mm2 - paper_fem_mm2) / paper_fem_mm2
                            if paper_fem_mm2 > 0.0 and np.isfinite(area_mm2)
                            else float("nan")
                        ),
                    }
                )
        named = NAMED_CONDITIONS.get(patient_id)
        named_row = None
        if named is not None:
            named_row = next(
                row
                for row in rows
                if row["modulus_kpa"] == named[0] and row["pressure_mmhg"] == named[1]
            )
        closest = _closest(rows, paper_fem_mm2)
        named_relative = None if named_row is None else named_row["relative_to_paper_fem"]
        plane_reproduced = bool(named_relative is not None and named_relative <= 0.05)
        cases.append(
            {
                "patient_id": patient_id,
                "paper_fem_area_mm2": paper_fem_mm2,
                "paper_cmr_area_mm2": paper_cmr_mm2,
                "paper_relative_error": paper_relative,
                "paper_named_condition": (
                    {"modulus_kpa": named[0], "pressure_mmhg": named[1]} if named else None
                ),
                "local_rest_midsection_mm2": float(rest_area_mm2),
                "local_named_condition_mm2": None if named_row is None else named_row["area_mm2"],
                "closest_local_condition": closest,
                "closest_is_different_condition": bool(
                    named is None
                    or closest["modulus_kpa"] != named[0]
                    or closest["pressure_mmhg"] != named[1]
                ),
                "measurement_plane_reproduced": plane_reproduced,
                "conditions": rows,
            }
        )
    reproduced = [case["patient_id"] for case in cases if case["measurement_plane_reproduced"]]
    report = {
        "source": "Pérez-Cualtán et al., Scientific Data, 2026",
        "local_area_definition": "z-median inner-wall slab convex hull",
        "paper_area_definition": "phase-contrast CMR measurement plane",
        "same_patients": True,
        "same_measurement_plane": bool(reproduced),
        "patients_within_5_percent_of_paper_fem_area": reproduced,
        "journal_use": (
            "같은 측정면 교차확인은 논문이 파일명을 적은 조건의 로컬 면적이 "
            "논문 FEM 면적의 5% 안일 때만 성립한다. "
            "다른 강성·압력에서 숫자가 가까워진 것은 측정면 일치가 아니다."
        ),
        "cases": cases,
    }
    output = output_folder(config_path, config, "validation")
    output.mkdir(parents=True, exist_ok=True)
    (output / "pulse_published_area_crosscheck.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="PULSE 공개 단면적과 로컬 FEM 단면 대조")
    parser.add_argument("--config", type=Path, default=Path("config.yaml"))
    args = parser.parse_args()
    report = crosscheck(args.config.resolve())
    brief = [
        {
            "patient": case["patient_id"],
            "paper_fem_mm2": case["paper_fem_area_mm2"],
            "local_named_mm2": case["local_named_condition_mm2"],
            "closest": case["closest_local_condition"],
            "plane_reproduced": case["measurement_plane_reproduced"],
        }
        for case in report["cases"]
    ]
    print(json.dumps(brief, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
