from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from .build_manifest import ALL_PATIENTS
from .project_paths import dataset_root, output_folder
from .vtk_loader import build_xpbd_mesh


def _face_counts(tets: np.ndarray) -> np.ndarray:
    faces = np.concatenate(
        (
            tets[:, [1, 2, 3]],
            tets[:, [0, 3, 2]],
            tets[:, [0, 1, 3]],
            tets[:, [0, 2, 1]],
        ),
        axis=0,
    )
    _, counts = np.unique(np.sort(faces, axis=1), axis=0, return_counts=True)
    return counts


def _tet_quality(points: np.ndarray, tets: np.ndarray, volumes: np.ndarray) -> np.ndarray:
    pairs = np.asarray(((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)))
    edge_vectors = points[tets[:, pairs[:, 1]]] - points[tets[:, pairs[:, 0]]]
    max_edge = np.linalg.norm(edge_vectors, axis=2).max(axis=1)
    return 6.0 * np.abs(volumes) / np.maximum(max_edge**3, 1.0e-30)


def validate_meshes(config_path: Path) -> tuple[pd.DataFrame, dict]:
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    root = dataset_root(config_path, config)
    records: list[dict] = []
    for patient_id in ALL_PATIENTS:
        mesh = build_xpbd_mesh(root, patient_id)
        counts = _face_counts(mesh.tets)
        quality = _tet_quality(mesh.rest_points_m, mesh.tets, mesh.tet_rest_volumes_m3)
        records.append(
            {
                "patient_id": patient_id,
                "points": len(mesh.rest_points_m),
                "wedges": len(mesh.wedges),
                "tets": len(mesh.tets),
                "edges": len(mesh.edges),
                "fixed_nodes": int(mesh.fixed_mask.sum()),
                "inner_nodes": int(mesh.inner_mask.sum()),
                "pressure_triangles": len(mesh.pressure_triangles),
                "negative_or_zero_tets": int(np.count_nonzero(mesh.tet_rest_volumes_m3 <= 0.0)),
                "minimum_tet_volume_mm3": float(
                    np.min(np.abs(mesh.tet_rest_volumes_m3)) * 1.0e9
                ),
                "total_wall_volume_ml": float(
                    np.sum(np.abs(mesh.tet_rest_volumes_m3)) * 1.0e6
                ),
                "quality_min": float(np.min(quality)),
                "quality_p01": float(np.percentile(quality, 1)),
                "quality_median": float(np.median(quality)),
                "boundary_faces": int(np.count_nonzero(counts == 1)),
                "interior_faces": int(np.count_nonzero(counts == 2)),
                "nonmanifold_faces": int(np.count_nonzero(counts > 2)),
            }
        )
        print(
            f"P{patient_id:02d}: points={len(mesh.rest_points_m)}, "
            f"tets={len(mesh.tets)}, quality_min={quality.min():.5g}"
        )

    frame = pd.DataFrame.from_records(records)
    report = {
        "patients_checked": len(frame),
        "all_positive_tets": bool(frame["negative_or_zero_tets"].eq(0).all()),
        "all_manifold_tetra_meshes": bool(frame["nonmanifold_faces"].eq(0).all()),
        "all_pressure_surfaces_present": bool(frame["pressure_triangles"].gt(0).all()),
        "minimum_quality": float(frame["quality_min"].min()),
        "minimum_tet_volume_mm3": float(frame["minimum_tet_volume_mm3"].min()),
        "stage1_mesh_pass": bool(
            frame["negative_or_zero_tets"].eq(0).all()
            and frame["nonmanifold_faces"].eq(0).all()
            and frame["pressure_triangles"].gt(0).all()
        ),
    }
    return frame, report


def main() -> None:
    parser = argparse.ArgumentParser(description="PULSE 사면체 변환 품질 검사")
    parser.add_argument("--config", type=Path, default=Path("config.yaml"))
    args = parser.parse_args()
    config_path = args.config.resolve()
    frame, report = validate_meshes(config_path)
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    output = output_folder(config_path, config, "data_qc")
    output.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output / "tetra_mesh_quality.csv", index=False)
    (output / "tetra_mesh_quality.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
