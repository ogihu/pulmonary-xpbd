"""환자 1–5 기준 조건에서 FEM과 XPBD가 어디서 어긋나는지 분해한다."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import yaml

from .project_paths import REFERENCE_COORDINATE_FILE, dataset_root, output_folder
from .vtk_loader import (
    FIXED_ARRAYS,
    _point_array,
    grid_points_m,
    load_reference_points,
    read_unstructured_grid,
    result_path,
)

PATIENTS = (1, 2, 3, 4, 5)


def _summary(rest: np.ndarray, fem: np.ndarray, xpbd: np.ndarray, mask: np.ndarray) -> dict:
    target = fem - rest
    predicted = xpbd - rest
    use = mask & (np.linalg.norm(target, axis=1) > 1.0e-6)
    if not np.any(use):
        return {"nodes": 0}
    t = target[use]
    p = predicted[use]
    t_norm = np.linalg.norm(t, axis=1)
    p_norm = np.linalg.norm(p, axis=1)
    cosine = np.einsum("ij,ij->i", t, p) / np.maximum(t_norm * p_norm, 1.0e-15)
    denom = float(np.dot(p.ravel(), p.ravel()))
    scale = float(np.dot(p.ravel(), t.ravel()) / denom) if denom > 0.0 else float("nan")
    residual = np.linalg.norm(scale * p - t, axis=1)
    raw = np.linalg.norm(p - t, axis=1)
    target_rms = float(np.sqrt(np.mean(t_norm**2)))
    return {
        "nodes": int(use.sum()),
        "displacement_ratio": float(np.sqrt(np.mean(p_norm**2)) / target_rms),
        "relative_rmse": float(np.sqrt(np.mean(raw**2)) / target_rms),
        "rmse_after_best_scale": float(np.sqrt(np.mean(residual**2)) / target_rms),
        "best_scale": scale,
        "cosine_mean": float(np.mean(cosine)),
        "cosine_p10": float(np.percentile(cosine, 10)),
        "opposite_direction_fraction": float(np.mean(cosine < 0.0)),
    }


def main() -> None:
    config_path = Path(__file__).resolve().parents[1] / "config.yaml"
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    root = dataset_root(config_path, config)
    stage_root = output_folder(config_path, config, "stages")
    rows = []
    for patient_id in PATIENTS:
        fem_path = result_path(root, patient_id, 206, 20)
        xpbd_path = (
            stage_root
            / f"patient_{patient_id:02d}"
            / f"XPBD_PATIENT_{patient_id:02d}_MODULUS_206_PRESSURE_20.vtk"
        )
        fem_grid = read_unstructured_grid(fem_path)
        rest = load_reference_points(root / REFERENCE_COORDINATE_FILE, patient_id)
        fem = grid_points_m(fem_grid)
        xpbd = grid_points_m(read_unstructured_grid(xpbd_path))
        fixed = np.zeros(len(rest), dtype=bool)
        ends = {}
        for name in FIXED_ARRAYS:
            mask = _point_array(fem_grid, name).astype(bool)
            fixed |= mask
            ends[name.split(":")[0]] = rest[mask].mean(axis=0)
        moving = ~fixed
        labels = np.full(len(rest), "wall", dtype=object)
        centres = np.stack(list(ends.values()))
        names = list(ends)
        nearest = np.linalg.norm(rest[:, None, :] - centres[None, :, :], axis=2).argmin(axis=1)
        for index, name in enumerate(names):
            labels[nearest == index] = name
        regions = {"all_moving": _summary(rest, fem, xpbd, moving)}
        for name in names:
            regions[name] = _summary(rest, fem, xpbd, moving & (labels == name))
        rows.append({"patient_id": patient_id, "fixed_nodes": int(fixed.sum()), "regions": regions})
    report = {
        "meaning": {
            "cosine_mean": "변위 방향 cosine의 평균. 노드 일치 퍼센트가 아니다.",
            "rmse_after_best_scale": "XPBD 변위장에 최적 배율을 곱한 뒤에도 남는 FEM 대비 상대 RMSE. 계수로 지울 수 없는 모양 오차다.",
            "best_scale": "XPBD 변위를 FEM 크기에 맞추는 스칼라. 1이면 크기가 이미 맞다.",
        },
        "patients": rows,
    }
    path = output_folder(config_path, config, "validation") / "transfer_mismatch_206kPa_20mmHg.json"
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    brief = []
    for row in rows:
        all_moving = row["regions"]["all_moving"]
        brief.append(
            {
                "patient_id": row["patient_id"],
                "best_scale": round(all_moving["best_scale"], 3),
                "relative_rmse": round(all_moving["relative_rmse"], 3),
                "rmse_after_best_scale": round(all_moving["rmse_after_best_scale"], 3),
                "cosine_mean": round(all_moving["cosine_mean"], 3),
                "cosine_p10": round(all_moving["cosine_p10"], 3),
                "opposite_fraction": round(all_moving["opposite_direction_fraction"], 3),
                "regions": {
                    name: {
                        "cosine": round(stats["cosine_mean"], 3),
                        "rmse_after_scale": round(stats["rmse_after_best_scale"], 3),
                    }
                    for name, stats in row["regions"].items()
                    if name != "all_moving" and stats.get("nodes", 0) > 0
                },
            }
        )
    print(json.dumps(brief, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
