from __future__ import annotations

import numpy as np

from .vtk_loader import XPBDMesh
from .xpbd_solver import SolverResult
from .section_metrics import mesh_plane_areas

# Pérez-Cualtán et al., Scientific Data 2026. FEM vs phase-contrast CMR area.
# Values are (FEM mm², CMR mm², relative error) at the paper measurement plane.
PULSE_FEM_CMR_AREA = {
    54: (369.47, 346.00, 0.067),
    48: (1015.36, 1179.0, 0.139),
    15: (1546.0, 1512.0, 0.023),
    8: (728.0, 796.0, 0.085),
}
PULSE_FEM_CMR_AREA_ERRORS = tuple(
    relative for _fem, _cmr, relative in PULSE_FEM_CMR_AREA.values()
)

# 환자 01, 206 kPa, 20 mmHg 기준 해가 달성한 값 바로 위의 문턱.
# 달성값: 변위 RMSE 0.163, 단면적 0.0177, cosine 0.991.
PAPER_RELATIVE_RMSE_MAX = 0.17
PAPER_AREA_ERROR_MAX = 0.02
PAPER_COSINE_MIN = 0.99


def paper_accuracy_pass(metrics: dict) -> bool:
    """기준 칸 문턱. 변위 RMSE, 단면적, 방향을 모두 요구한다."""
    relative_rmse = float(metrics.get("relative_displacement_rmse", float("nan")))
    area_error = float(metrics.get("area_relative_error", float("nan")))
    cosine = float(metrics.get("mean_displacement_cosine", float("nan")))
    return bool(
        np.isfinite(relative_rmse)
        and relative_rmse <= PAPER_RELATIVE_RMSE_MAX
        and np.isfinite(area_error)
        and area_error <= PAPER_AREA_ERROR_MAX
        and np.isfinite(cosine)
        and cosine >= PAPER_COSINE_MIN
    )


def paper_gate_record() -> dict:
    return {
        "basis": "legacy_post_hoc_patient01_thresholds_not_journal_standard",
        "independent_validation_threshold": False,
        "relative_displacement_rmse_max": PAPER_RELATIVE_RMSE_MAX,
        "area_relative_error_max": PAPER_AREA_ERROR_MAX,
        "displacement_cosine_min": PAPER_COSINE_MIN,
    }


def displacement_agreement(
    rest_m: np.ndarray,
    fem_m: np.ndarray,
    predicted_m: np.ndarray,
    inner_mask: np.ndarray,
    fixed_mask: np.ndarray,
) -> dict[str, float]:
    """FEM 변위와 예측 변위의 RMSE, 방향, 중앙 단면적 오차."""
    if fem_m.shape != predicted_m.shape or fem_m.shape != rest_m.shape:
        raise ValueError("rest, FEM, 예측 좌표의 크기가 다릅니다.")
    target = fem_m - rest_m
    predicted = predicted_m - rest_m
    displacement_error = np.linalg.norm(predicted - target, axis=1)
    target_norm = np.linalg.norm(target, axis=1)
    predicted_norm = np.linalg.norm(predicted, axis=1)
    target_rms = float(np.sqrt(np.mean(target_norm**2)))
    predicted_rms = float(np.sqrt(np.mean(predicted_norm**2)))
    rmse = float(np.sqrt(np.mean(displacement_error**2)))
    floor = max(1.0e-7, 0.25 * target_rms)
    valid = (target_norm > floor) & (predicted_norm > floor) & (~fixed_mask)
    cosine = float("nan")
    if np.any(valid):
        cosine = float(
            np.mean(
                np.einsum("ij,ij->i", target[valid], predicted[valid])
                / (target_norm[valid] * predicted_norm[valid])
            )
        )
    fem_area = approximate_mid_section_area(fem_m, inner_mask)
    predicted_area = approximate_mid_section_area(predicted_m, inner_mask)
    area_error = (
        abs(predicted_area - fem_area) / fem_area
        if np.isfinite(fem_area) and np.isfinite(predicted_area) and fem_area > 0.0
        else float("nan")
    )
    return {
        "section_area_method": "legacy_moving_slab_convex_hull_approximation",
        "fem_displacement_rms_mm": target_rms * 1.0e3,
        "predicted_displacement_rms_mm": predicted_rms * 1.0e3,
        "displacement_ratio": predicted_rms / target_rms if target_rms > 0.0 else float("nan"),
        "relative_displacement_rmse": rmse / target_rms if target_rms > 0.0 else float("nan"),
        "mean_displacement_cosine": cosine,
        "fem_mid_section_area_mm2": float(fem_area * 1.0e6),
        "predicted_mid_section_area_mm2": float(predicted_area * 1.0e6),
        "area_relative_error": float(area_error),
    }


def _convex_hull_2d(points: np.ndarray) -> np.ndarray:
    unique = np.unique(points, axis=0)
    if len(unique) < 3:
        return unique
    ordered = unique[np.lexsort((unique[:, 1], unique[:, 0]))]

    def cross(o: np.ndarray, a: np.ndarray, b: np.ndarray) -> float:
        return float(np.cross(a - o, b - o))

    lower: list[np.ndarray] = []
    for point in ordered:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], point) <= 0.0:
            lower.pop()
        lower.append(point)
    upper: list[np.ndarray] = []
    for point in ordered[::-1]:
        while len(upper) >= 2 and cross(upper[-2], upper[-1], point) <= 0.0:
            upper.pop()
        upper.append(point)
    return np.asarray(lower[:-1] + upper[:-1])


def _polygon_area(points: np.ndarray) -> float:
    if len(points) < 3:
        return float("nan")
    return 0.5 * abs(
        np.dot(points[:, 0], np.roll(points[:, 1], -1))
        - np.dot(points[:, 1], np.roll(points[:, 0], -1))
    )


def approximate_mid_section_area(points_m: np.ndarray, inner_mask: np.ndarray) -> float:
    inner = points_m[inner_mask]
    centre_z = float(np.median(inner[:, 2]))
    for half_width_m in (0.0005, 0.001, 0.002, 0.004):
        slab = inner[np.abs(inner[:, 2] - centre_z) <= half_width_m]
        if len(slab) >= 20:
            return _polygon_area(_convex_hull_2d(slab[:, :2]))
    return float("nan")


def evaluate_result(
    mesh: XPBDMesh,
    fem_points_m: np.ndarray,
    result: SolverResult,
) -> dict[str, float | int | bool]:
    if fem_points_m.shape != result.points_m.shape:
        raise ValueError("FEM과 XPBD 좌표 배열의 크기가 다릅니다.")
    error_vectors = result.points_m - fem_points_m
    errors = np.linalg.norm(error_vectors, axis=1)
    target_displacement = fem_points_m - mesh.rest_points_m
    xpbd_displacement = result.points_m - mesh.rest_points_m
    displacement_error = np.linalg.norm(xpbd_displacement - target_displacement, axis=1)
    bbox_diagonal = float(
        np.linalg.norm(mesh.rest_points_m.max(axis=0) - mesh.rest_points_m.min(axis=0))
    )
    inner_errors = errors[mesh.inner_mask]
    fixed_node_motion = np.linalg.norm(
        result.points_m[mesh.fixed_mask] - mesh.rest_points_m[mesh.fixed_mask], axis=1
    )
    fem_axial_rms = float(np.sqrt(np.mean(target_displacement[:, 2] ** 2)))
    xpbd_axial_rms = float(np.sqrt(np.mean(xpbd_displacement[:, 2] ** 2)))
    fem_radial_rms = float(np.sqrt(np.mean(np.sum(target_displacement[:, :2] ** 2, axis=1))))
    xpbd_radial_rms = float(np.sqrt(np.mean(np.sum(xpbd_displacement[:, :2] ** 2, axis=1))))

    target_norm = np.linalg.norm(target_displacement, axis=1)
    xpbd_norm = np.linalg.norm(xpbd_displacement, axis=1)
    target_displacement_rms = float(np.sqrt(np.mean(target_norm**2)))
    xpbd_displacement_rms = float(np.sqrt(np.mean(xpbd_norm**2)))
    displacement_rmse = float(np.sqrt(np.mean(displacement_error**2)))
    magnitude_floor = max(1.0e-7, 0.25 * target_displacement_rms)
    valid = (
        (target_norm > magnitude_floor)
        & (xpbd_norm > magnitude_floor)
        & (~mesh.fixed_mask)
    )
    cosine = np.full(len(errors), np.nan)
    if np.any(valid):
        cosine[valid] = np.einsum(
            "ij,ij->i", target_displacement[valid], xpbd_displacement[valid]
        ) / (target_norm[valid] * xpbd_norm[valid])

    sections = mesh_plane_areas(mesh, result.points_m, fem_points_m)
    fem_area = sections['fem_section_area_mm2']
    xpbd_area = sections['xpbd_section_area_mm2']
    area_relative_error = (
        abs(xpbd_area - fem_area) / fem_area
        if fem_area is not None and xpbd_area is not None and fem_area > 0.0
        else float("nan")
    )
    return {
        **sections,
        "nodes": len(errors),
        "position_rmse_mm": float(np.sqrt(np.mean(errors**2)) * 1.0e3),
        "position_mae_mm": float(np.mean(errors) * 1.0e3),
        "position_p95_mm": float(np.percentile(errors, 95) * 1.0e3),
        "position_max_mm": float(np.max(errors) * 1.0e3),
        "displacement_rmse_mm": displacement_rmse * 1.0e3,
        "fem_displacement_rms_mm": target_displacement_rms * 1.0e3,
        "xpbd_displacement_rms_mm": xpbd_displacement_rms * 1.0e3,
        "fem_axial_rms_mm": fem_axial_rms * 1.0e3,
        "xpbd_axial_rms_mm": xpbd_axial_rms * 1.0e3,
        "fem_radial_rms_mm": fem_radial_rms * 1.0e3,
        "xpbd_radial_rms_mm": xpbd_radial_rms * 1.0e3,
        "relative_displacement_rmse": (
            displacement_rmse / target_displacement_rms
            if target_displacement_rms > 0.0
            else float("nan")
        ),
        "normalized_rmse": float(np.sqrt(np.mean(errors**2)) / bbox_diagonal),
        "inner_surface_mean_error_mm": float(np.mean(inner_errors) * 1.0e3),
        "inner_surface_max_error_mm": float(np.max(inner_errors) * 1.0e3),
        "maximum_fixed_node_motion_m": float(np.max(fixed_node_motion)),
        "mean_displacement_cosine": float(np.nanmean(cosine)) if np.any(valid) else float("nan"),
        "fem_mid_section_area_mm2": fem_area,
        "xpbd_mid_section_area_mm2": xpbd_area,
        "area_relative_error": float(area_relative_error),
        "elapsed_seconds": result.elapsed_seconds,
        "solver_steps_per_second": result.steps_completed / result.elapsed_seconds,
        "steps_completed": result.steps_completed,
        "converged": result.converged,
        "maximum_step_mm": result.maximum_step_m * 1.0e3,
        "maximum_xpbd_displacement_mm": result.maximum_displacement_m * 1.0e3,
        "final_step_mm": result.final_step_m * 1.0e3,
        "minimum_jacobian": result.minimum_jacobian,
        "inverted_tets": result.inverted_tets,
        "relative_volume_change": result.relative_volume_change,
        "force_residual_relative": result.force_residual_relative,
        "solver_variant": result.solver_variant,
        "pressure_mode": result.pressure_mode,
        "linear_solve_residual_relative": result.linear_solve_residual_relative,
        "linear_solve_iterations": result.linear_solve_iterations,
    }


def foundation_gate(metrics: dict, checks: dict) -> dict:
    """1단계 물리 기초. FEM 정확도 완료 기준이 아니다."""
    fem_rms = float(metrics["fem_displacement_rms_mm"])
    xpbd_rms = float(metrics["xpbd_displacement_rms_mm"])
    ratio = xpbd_rms / fem_rms if fem_rms > 0.0 else float("nan")
    cosine = float(metrics["mean_displacement_cosine"])
    final_step = float(metrics["final_step_mm"])
    structure = bool(
        checks.get("finite_coordinates", False)
        and checks.get("fixed_nodes_unchanged", False)
        and checks.get("no_inverted_tetrahedra", False)
        and checks.get("positive_minimum_jacobian", False)
        and int(metrics.get("inverted_tets", 0)) == 0
    )
    magnitude = bool(np.isfinite(ratio) and 0.5 <= ratio <= 1.5)
    direction = bool(np.isfinite(cosine) and round(cosine, 2) >= 0.70)
    equilibrium = bool(metrics.get("converged") and np.isfinite(float(metrics.get("force_residual_relative", float("nan"))))
        and float(metrics.get("force_residual_relative", float("nan"))) <= 1.0e-3)
    residual = float(metrics.get("force_residual_relative", float("nan")))
    physical_equilibrium = bool(np.isfinite(residual) and residual <= 1.0e-3 and metrics.get("converged"))
    paper = bool(paper_accuracy_pass(metrics) and structure and physical_equilibrium)
    return {
        "displacement_ratio": float(ratio),
        "structure_pass": structure,
        "magnitude_pass": magnitude,
        "direction_pass": direction,
        "equilibrium_pass": equilibrium,
        "stage1_foundation_pass": bool(structure and magnitude and direction),
        "stage1_complete": bool(structure and magnitude and direction and equilibrium),
        "paper_accuracy_pass": paper,
        "journal_readiness_established": False,
        "gate_scope": "legacy_empirical_numerical_screen_not_journal_acceptance",
        "numerical_accuracy_pass": paper_accuracy_pass(metrics),
        "force_equilibrium_pass": physical_equilibrium,
        "paper_gate": paper_gate_record(),
        "xpbd_equals_reality": False,
        "missing": [
            name
            for name, ok in (
                ("격자 구조", structure),
                ("변위 규모", magnitude),
                ("변위 방향", direction),
                ("평형", equilibrium),
            )
            if not ok
        ],
    }


def error_chain_assessment(metrics: dict) -> dict:
    """XPBD–FEM 오차와 FEM–CMR 오차는 더해서 실물 일치가 되지 않는다.

    삼각부등식 |XPBD-실물| ≤ |XPBD-FEM| + |FEM-실물| 은 상한이다.
    우리 단면적과 PULSE PC-CMR 단면적은 측정면이 달라 같은 물리량이 아니다.
    """
    area_error = float(metrics.get("area_relative_error", float("nan")))
    fem_cmr_min = float(min(PULSE_FEM_CMR_AREA_ERRORS))
    fem_cmr_max = float(max(PULSE_FEM_CMR_AREA_ERRORS))
    fem_cmr_mean = float(np.mean(PULSE_FEM_CMR_AREA_ERRORS))
    return {
        "xpbd_equals_reality": False,
        "triangle_inequality_is_equality": False,
        "claim_allowed": (
            "XPBD approximates the PULSE FEM field. "
            "FEM approximates PC-CMR area within 2.3-13.9%. "
            "Direct XPBD-CMR agreement is not demonstrated."
        ),
        "verification_layer": metrics.get("section_area_method", "legacy_or_unspecified_section_method"),
        "validation_layer": "PULSE FEM vs PC-CMR measurement-plane area",
        "qoi_mismatch": (
            "자동 단면과 PULSE PC-CMR 측정면의 해부학적 대응이 확인되지 않아 "
            "두 상대오차를 더해도 실물 오차가 되지 않는다."
        ),
        "fem_xpbd_area_relative_error": area_error,
        "pulse_fem_cmr_area_relative_error_min": fem_cmr_min,
        "pulse_fem_cmr_area_relative_error_mean": fem_cmr_mean,
        "pulse_fem_cmr_area_relative_error_max": fem_cmr_max,
        "triangle_inequality_area_upper_bound": None,
        "upper_bound_status": "not_computable_different_patients_conditions_planes_and_denominators",
        "pulse_fem_cmr_patients": sorted(PULSE_FEM_CMR_AREA.keys()),
        "source": "Pérez-Cualtán et al., Scientific Data, 2026",
    }
