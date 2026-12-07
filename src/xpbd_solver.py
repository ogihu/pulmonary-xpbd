from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter

import numpy as np
from numba import njit

from .vtk_loader import MMHG_TO_PA, XPBDMesh


@dataclass
class SolverSettings:
    dt_seconds: float
    steps: int
    iterations: int
    damping: float
    convergence_tolerance_m: float
    convergence_window: int
    maximum_displacement_m: float
    density_kg_m3: float
    poisson_ratio: float
    baseline_pressure_mmhg: float
    edge_compliance_multiplier: float = 1.0
    volume_compliance_multiplier: float = 1.0


@dataclass
class SolverResult:
    points_m: np.ndarray
    elapsed_seconds: float
    steps_completed: int
    converged: bool
    maximum_step_m: float
    maximum_displacement_m: float
    final_step_m: float = float("nan")
    minimum_jacobian: float = float("nan")
    inverted_tets: int = 0
    relative_volume_change: float = float("nan")
    force_residual_relative: float = float("nan")
    solver_variant: str = "legacy_unverified"
    pressure_mode: str = "legacy_current_area_incremental"
    linear_solve_residual_relative: float = float('nan')
    linear_solve_iterations: int = 0


@njit(cache=True)
def _add_pressure_forces(
    points: np.ndarray,
    triangles: np.ndarray,
    pressure_pa: float,
    force_sign: float,
    forces: np.ndarray,
) -> None:
    for t in range(triangles.shape[0]):
        i, j, k = triangles[t, 0], triangles[t, 1], triangles[t, 2]
        e1x = points[j, 0] - points[i, 0]
        e1y = points[j, 1] - points[i, 1]
        e1z = points[j, 2] - points[i, 2]
        e2x = points[k, 0] - points[i, 0]
        e2y = points[k, 1] - points[i, 1]
        e2z = points[k, 2] - points[i, 2]
        scale = force_sign * pressure_pa / 6.0
        fx = scale * (e1y * e2z - e1z * e2y)
        fy = scale * (e1z * e2x - e1x * e2z)
        fz = scale * (e1x * e2y - e1y * e2x)
        forces[i, 0] += fx
        forces[i, 1] += fy
        forces[i, 2] += fz
        forces[j, 0] += fx
        forces[j, 1] += fy
        forces[j, 2] += fz
        forces[k, 0] += fx
        forces[k, 1] += fy
        forces[k, 2] += fz


@njit(cache=True)
def _solve_edges(
    points: np.ndarray,
    edges: np.ndarray,
    rest_lengths: np.ndarray,
    inverse_mass: np.ndarray,
    compliance_tilde: np.ndarray,
    lagrange: np.ndarray,
) -> None:
    for c in range(edges.shape[0]):
        i, j = edges[c, 0], edges[c, 1]
        wi, wj = inverse_mass[i], inverse_mass[j]
        if wi + wj == 0.0:
            continue
        dx = points[j, 0] - points[i, 0]
        dy = points[j, 1] - points[i, 1]
        dz = points[j, 2] - points[i, 2]
        length = np.sqrt(dx * dx + dy * dy + dz * dz)
        if length < 1.0e-15:
            continue
        constraint = length - rest_lengths[c]
        denominator = wi + wj + compliance_tilde[c]
        dlambda = (-constraint - compliance_tilde[c] * lagrange[c]) / denominator
        scale_i = wi * dlambda / length
        scale_j = wj * dlambda / length
        points[i, 0] -= scale_i * dx
        points[i, 1] -= scale_i * dy
        points[i, 2] -= scale_i * dz
        points[j, 0] += scale_j * dx
        points[j, 1] += scale_j * dy
        points[j, 2] += scale_j * dz
        lagrange[c] += dlambda


@njit(cache=True)
def _solve_volumes(
    points: np.ndarray,
    tets: np.ndarray,
    rest_volumes: np.ndarray,
    inverse_mass: np.ndarray,
    compliance_tilde: np.ndarray,
    lagrange: np.ndarray,
) -> None:
    for c in range(tets.shape[0]):
        i0, i1, i2, i3 = tets[c, 0], tets[c, 1], tets[c, 2], tets[c, 3]
        b0 = points[i1, 0] - points[i0, 0]
        b1 = points[i1, 1] - points[i0, 1]
        b2 = points[i1, 2] - points[i0, 2]
        c0 = points[i2, 0] - points[i0, 0]
        c1 = points[i2, 1] - points[i0, 1]
        c2 = points[i2, 2] - points[i0, 2]
        d0 = points[i3, 0] - points[i0, 0]
        d1 = points[i3, 1] - points[i0, 1]
        d2 = points[i3, 2] - points[i0, 2]

        g10 = (c1 * d2 - c2 * d1) / 6.0
        g11 = (c2 * d0 - c0 * d2) / 6.0
        g12 = (c0 * d1 - c1 * d0) / 6.0
        g20 = (d1 * b2 - d2 * b1) / 6.0
        g21 = (d2 * b0 - d0 * b2) / 6.0
        g22 = (d0 * b1 - d1 * b0) / 6.0
        g30 = (b1 * c2 - b2 * c1) / 6.0
        g31 = (b2 * c0 - b0 * c2) / 6.0
        g32 = (b0 * c1 - b1 * c0) / 6.0
        g00 = -(g10 + g20 + g30)
        g01 = -(g11 + g21 + g31)
        g02 = -(g12 + g22 + g32)
        current = b0 * g10 + b1 * g11 + b2 * g12
        constraint = current - rest_volumes[c]
        denominator = (
            inverse_mass[i0] * (g00 * g00 + g01 * g01 + g02 * g02)
            + inverse_mass[i1] * (g10 * g10 + g11 * g11 + g12 * g12)
            + inverse_mass[i2] * (g20 * g20 + g21 * g21 + g22 * g22)
            + inverse_mass[i3] * (g30 * g30 + g31 * g31 + g32 * g32)
            + compliance_tilde[c]
        )
        if denominator < 1.0e-30:
            continue
        dlambda = (-constraint - compliance_tilde[c] * lagrange[c]) / denominator
        s0 = inverse_mass[i0] * dlambda
        s1 = inverse_mass[i1] * dlambda
        s2 = inverse_mass[i2] * dlambda
        s3 = inverse_mass[i3] * dlambda
        points[i0, 0] += s0 * g00
        points[i0, 1] += s0 * g01
        points[i0, 2] += s0 * g02
        points[i1, 0] += s1 * g10
        points[i1, 1] += s1 * g11
        points[i1, 2] += s1 * g12
        points[i2, 0] += s2 * g20
        points[i2, 1] += s2 * g21
        points[i2, 2] += s2 * g22
        points[i3, 0] += s3 * g30
        points[i3, 1] += s3 * g31
        points[i3, 2] += s3 * g32
        lagrange[c] += dlambda


def _constraint_compliances(
    mesh: XPBDMesh,
    modulus_pa: float,
    poisson_ratio: float,
    edge_multiplier: float,
    volume_multiplier: float,
    dt: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    edge_delta = mesh.rest_points_m[mesh.edges[:, 1]] - mesh.rest_points_m[mesh.edges[:, 0]]
    rest_lengths = np.linalg.norm(edge_delta, axis=1)
    safe_volume = np.maximum(mesh.edge_effective_volume_m3, 1.0e-18)
    edge_alpha = edge_multiplier * rest_lengths**2 / (modulus_pa * safe_volume)

    bulk_modulus = modulus_pa / (3.0 * (1.0 - 2.0 * poisson_ratio))
    volume_alpha = (
        volume_multiplier * np.abs(mesh.tet_rest_volumes_m3) / bulk_modulus
    )
    return rest_lengths, edge_alpha / (dt * dt), volume_alpha / (dt * dt)


def run_xpbd(
    mesh: XPBDMesh,
    modulus_kpa: float,
    pressure_mmhg: float,
    settings: SolverSettings,
) -> SolverResult:
    points = mesh.rest_points_m.copy()
    velocity = np.zeros_like(points)
    masses = settings.density_kg_m3 * mesh.node_volumes_m3
    inverse_mass = np.zeros_like(masses)
    movable = (~mesh.fixed_mask) & (masses > 0.0)
    inverse_mass[movable] = 1.0 / masses[movable]

    rest_lengths, edge_compliance, volume_compliance = _constraint_compliances(
        mesh,
        modulus_kpa * 1.0e3,
        settings.poisson_ratio,
        settings.edge_compliance_multiplier,
        settings.volume_compliance_multiplier,
        settings.dt_seconds,
    )
    incremental_pressure = max(
        0.0, pressure_mmhg - settings.baseline_pressure_mmhg
    ) * MMHG_TO_PA

    stable_steps = 0
    converged = False
    maximum_step = 0.0
    started = perf_counter()
    completed = 0
    for step in range(settings.steps):
        previous = points.copy()
        forces = np.zeros_like(points)
        load_fraction = (step + 1) / settings.steps
        # pressure_triangles are outward from the wall volume; the lumen pressure
        # acts in the opposite direction on the inner wall.
        _add_pressure_forces(
            points,
            mesh.pressure_triangles,
            incremental_pressure * load_fraction,
            -1.0,
            forces,
        )
        velocity[movable] = (
            settings.damping * velocity[movable]
            + settings.dt_seconds * forces[movable] * inverse_mass[movable, None]
        )
        points[movable] += settings.dt_seconds * velocity[movable]
        points[mesh.fixed_mask] = mesh.rest_points_m[mesh.fixed_mask]

        edge_lagrange = np.zeros(len(mesh.edges), dtype=np.float64)
        volume_lagrange = np.zeros(len(mesh.tets), dtype=np.float64)
        for _ in range(settings.iterations):
            _solve_edges(
                points,
                mesh.edges,
                rest_lengths,
                inverse_mass,
                edge_compliance,
                edge_lagrange,
            )
            _solve_volumes(
                points,
                mesh.tets,
                mesh.tet_rest_volumes_m3,
                inverse_mass,
                volume_compliance,
                volume_lagrange,
            )
            points[mesh.fixed_mask] = mesh.rest_points_m[mesh.fixed_mask]

        velocity[movable] = (points[movable] - previous[movable]) / settings.dt_seconds
        velocity[mesh.fixed_mask] = 0.0
        step_displacement = np.linalg.norm(points - previous, axis=1).max()
        total_displacement = np.linalg.norm(points - mesh.rest_points_m, axis=1).max()
        maximum_step = max(maximum_step, float(step_displacement))
        completed = step + 1
        if not np.isfinite(points).all() or total_displacement > settings.maximum_displacement_m:
            raise FloatingPointError(
                f"XPBD가 발산했습니다: 최대 변위 {total_displacement * 1e3:.3f} mm"
            )
        if step_displacement <= settings.convergence_tolerance_m:
            stable_steps += 1
            if stable_steps >= settings.convergence_window:
                converged = True
                break
        else:
            stable_steps = 0

    elapsed = perf_counter() - started
    return SolverResult(
        points_m=points,
        elapsed_seconds=elapsed,
        steps_completed=completed,
        converged=converged,
        maximum_step_m=maximum_step,
        maximum_displacement_m=float(
            np.linalg.norm(points - mesh.rest_points_m, axis=1).max()
        ),
        final_step_m=float(step_displacement),
    )
