from __future__ import annotations

from time import perf_counter

import numpy as np
from numba import njit

from .vtk_loader import MMHG_TO_PA, XPBDMesh
from .xpbd_solver import SolverResult, SolverSettings, _add_pressure_forces


def lame_parameters(modulus_pa: float, poisson_ratio: float) -> tuple[float, float]:
    if modulus_pa <= 0.0:
        raise ValueError("탄성계수는 0보다 커야 합니다.")
    if not (-1.0 < poisson_ratio < 0.495):
        raise ValueError("포아송비는 -1보다 크고 0.495보다 작아야 합니다.")
    shear = modulus_pa / (2.0 * (1.0 + poisson_ratio))
    lame_lambda = (
        modulus_pa
        * poisson_ratio
        / ((1.0 + poisson_ratio) * (1.0 - 2.0 * poisson_ratio))
    )
    return shear, lame_lambda


@njit(cache=True)
def _solve_stable_neo_hookean(
    points: np.ndarray,
    tets: np.ndarray,
    dm_inverse: np.ndarray,
    rest_volumes: np.ndarray,
    minimum_altitude: np.ndarray,
    inverse_mass: np.ndarray,
    shear_modulus: float,
    lame_lambda: float,
    compliance_tilde: float,
    correction_fraction: float,
    lagrange: np.ndarray,
    reverse: bool,
) -> None:
    count = tets.shape[0]
    for sequence_index in range(count):
        element = count - 1 - sequence_index if reverse else sequence_index
        i0 = tets[element, 0]
        i1 = tets[element, 1]
        i2 = tets[element, 2]
        i3 = tets[element, 3]

        b0 = points[i1, 0] - points[i0, 0]
        b1 = points[i1, 1] - points[i0, 1]
        b2 = points[i1, 2] - points[i0, 2]
        c0 = points[i2, 0] - points[i0, 0]
        c1 = points[i2, 1] - points[i0, 1]
        c2 = points[i2, 2] - points[i0, 2]
        d0 = points[i3, 0] - points[i0, 0]
        d1 = points[i3, 1] - points[i0, 1]
        d2 = points[i3, 2] - points[i0, 2]
        inv = dm_inverse[element]

        f00 = b0 * inv[0, 0] + c0 * inv[1, 0] + d0 * inv[2, 0]
        f01 = b0 * inv[0, 1] + c0 * inv[1, 1] + d0 * inv[2, 1]
        f02 = b0 * inv[0, 2] + c0 * inv[1, 2] + d0 * inv[2, 2]
        f10 = b1 * inv[0, 0] + c1 * inv[1, 0] + d1 * inv[2, 0]
        f11 = b1 * inv[0, 1] + c1 * inv[1, 1] + d1 * inv[2, 1]
        f12 = b1 * inv[0, 2] + c1 * inv[1, 2] + d1 * inv[2, 2]
        f20 = b2 * inv[0, 0] + c2 * inv[1, 0] + d2 * inv[2, 0]
        f21 = b2 * inv[0, 1] + c2 * inv[1, 1] + d2 * inv[2, 1]
        f22 = b2 * inv[0, 2] + c2 * inv[1, 2] + d2 * inv[2, 2]

        cof00 = f11 * f22 - f12 * f21
        cof01 = f12 * f20 - f10 * f22
        cof02 = f10 * f21 - f11 * f20
        cof10 = f02 * f21 - f01 * f22
        cof11 = f00 * f22 - f02 * f20
        cof12 = f01 * f20 - f00 * f21
        cof20 = f01 * f12 - f02 * f11
        cof21 = f02 * f10 - f00 * f12
        cof22 = f00 * f11 - f01 * f10
        jacobian = f00 * cof00 + f01 * cof01 + f02 * cof02
        invariant = (
            f00 * f00 + f01 * f01 + f02 * f02
            + f10 * f10 + f11 * f11 + f12 * f12
            + f20 * f20 + f21 * f21 + f22 * f22
        )
        j_minus_one = jacobian - 1.0
        density = (
            0.5 * shear_modulus * (invariant - 3.0)
            - shear_modulus * j_minus_one
            + 0.5 * lame_lambda * j_minus_one * j_minus_one
        )
        energy = rest_volumes[element] * density
        energy_floor = 1.0e-14 * shear_modulus * rest_volumes[element]
        if not np.isfinite(energy) or energy <= energy_floor:
            continue
        constraint = np.sqrt(2.0 * energy)
        pressure_term = lame_lambda * j_minus_one - shear_modulus

        p00 = shear_modulus * f00 + pressure_term * cof00
        p01 = shear_modulus * f01 + pressure_term * cof01
        p02 = shear_modulus * f02 + pressure_term * cof02
        p10 = shear_modulus * f10 + pressure_term * cof10
        p11 = shear_modulus * f11 + pressure_term * cof11
        p12 = shear_modulus * f12 + pressure_term * cof12
        p20 = shear_modulus * f20 + pressure_term * cof20
        p21 = shear_modulus * f21 + pressure_term * cof21
        p22 = shear_modulus * f22 + pressure_term * cof22
        volume = rest_volumes[element]

        h00 = volume * (p00 * inv[0, 0] + p01 * inv[0, 1] + p02 * inv[0, 2])
        h01 = volume * (p00 * inv[1, 0] + p01 * inv[1, 1] + p02 * inv[1, 2])
        h02 = volume * (p00 * inv[2, 0] + p01 * inv[2, 1] + p02 * inv[2, 2])
        h10 = volume * (p10 * inv[0, 0] + p11 * inv[0, 1] + p12 * inv[0, 2])
        h11 = volume * (p10 * inv[1, 0] + p11 * inv[1, 1] + p12 * inv[1, 2])
        h12 = volume * (p10 * inv[2, 0] + p11 * inv[2, 1] + p12 * inv[2, 2])
        h20 = volume * (p20 * inv[0, 0] + p21 * inv[0, 1] + p22 * inv[0, 2])
        h21 = volume * (p20 * inv[1, 0] + p21 * inv[1, 1] + p22 * inv[1, 2])
        h22 = volume * (p20 * inv[2, 0] + p21 * inv[2, 1] + p22 * inv[2, 2])

        inverse_constraint = 1.0 / constraint
        g10, g11, g12 = h00 * inverse_constraint, h10 * inverse_constraint, h20 * inverse_constraint
        g20, g21, g22 = h01 * inverse_constraint, h11 * inverse_constraint, h21 * inverse_constraint
        g30, g31, g32 = h02 * inverse_constraint, h12 * inverse_constraint, h22 * inverse_constraint
        g00 = -(g10 + g20 + g30)
        g01 = -(g11 + g21 + g31)
        g02 = -(g12 + g22 + g32)

        denominator = (
            inverse_mass[i0] * (g00 * g00 + g01 * g01 + g02 * g02)
            + inverse_mass[i1] * (g10 * g10 + g11 * g11 + g12 * g12)
            + inverse_mass[i2] * (g20 * g20 + g21 * g21 + g22 * g22)
            + inverse_mass[i3] * (g30 * g30 + g31 * g31 + g32 * g32)
            + compliance_tilde
        )
        if not np.isfinite(denominator) or denominator <= 1.0e-30:
            continue
        delta_lambda = (
            -constraint - compliance_tilde * lagrange[element]
        ) / denominator
        maximum_correction = correction_fraction * minimum_altitude[element]

        gradients = (
            (i0, g00, g01, g02),
            (i1, g10, g11, g12),
            (i2, g20, g21, g22),
            (i3, g30, g31, g32),
        )
        for node, gx, gy, gz in gradients:
            scale = inverse_mass[node] * delta_lambda
            cx, cy, cz = scale * gx, scale * gy, scale * gz
            correction_norm = np.sqrt(cx * cx + cy * cy + cz * cz)
            if correction_norm > maximum_correction and correction_norm > 0.0:
                limiter = maximum_correction / correction_norm
                cx, cy, cz = cx * limiter, cy * limiter, cz * limiter
            points[node, 0] += cx
            points[node, 1] += cy
            points[node, 2] += cz
        lagrange[element] += delta_lambda


@njit(cache=True)
def _solve_linear_elastic(
    points: np.ndarray,
    tets: np.ndarray,
    dm_inverse: np.ndarray,
    rest_volumes: np.ndarray,
    minimum_altitude: np.ndarray,
    inverse_mass: np.ndarray,
    shear_modulus: float,
    lame_lambda: float,
    compliance_tilde: float,
    correction_fraction: float,
    lagrange: np.ndarray,
    reverse: bool,
) -> None:
    """PULSE와 같은 등방 선형 탄성. 작은 변형률의 에너지를 XPBD 제약으로 푼다."""
    count = tets.shape[0]
    for sequence_index in range(count):
        element = count - 1 - sequence_index if reverse else sequence_index
        i0 = tets[element, 0]
        i1 = tets[element, 1]
        i2 = tets[element, 2]
        i3 = tets[element, 3]

        b0 = points[i1, 0] - points[i0, 0]
        b1 = points[i1, 1] - points[i0, 1]
        b2 = points[i1, 2] - points[i0, 2]
        c0 = points[i2, 0] - points[i0, 0]
        c1 = points[i2, 1] - points[i0, 1]
        c2 = points[i2, 2] - points[i0, 2]
        d0 = points[i3, 0] - points[i0, 0]
        d1 = points[i3, 1] - points[i0, 1]
        d2 = points[i3, 2] - points[i0, 2]
        inv = dm_inverse[element]

        f00 = b0 * inv[0, 0] + c0 * inv[1, 0] + d0 * inv[2, 0]
        f01 = b0 * inv[0, 1] + c0 * inv[1, 1] + d0 * inv[2, 1]
        f02 = b0 * inv[0, 2] + c0 * inv[1, 2] + d0 * inv[2, 2]
        f10 = b1 * inv[0, 0] + c1 * inv[1, 0] + d1 * inv[2, 0]
        f11 = b1 * inv[0, 1] + c1 * inv[1, 1] + d1 * inv[2, 1]
        f12 = b1 * inv[0, 2] + c1 * inv[1, 2] + d1 * inv[2, 2]
        f20 = b2 * inv[0, 0] + c2 * inv[1, 0] + d2 * inv[2, 0]
        f21 = b2 * inv[0, 1] + c2 * inv[1, 1] + d2 * inv[2, 1]
        f22 = b2 * inv[0, 2] + c2 * inv[1, 2] + d2 * inv[2, 2]

        e00 = f00 - 1.0
        e11 = f11 - 1.0
        e22 = f22 - 1.0
        e01 = 0.5 * (f01 + f10)
        e02 = 0.5 * (f02 + f20)
        e12 = 0.5 * (f12 + f21)
        trace = e00 + e11 + e22
        strain_sq = (
            e00 * e00
            + e11 * e11
            + e22 * e22
            + 2.0 * (e01 * e01 + e02 * e02 + e12 * e12)
        )
        density = shear_modulus * strain_sq + 0.5 * lame_lambda * trace * trace
        energy = rest_volumes[element] * density
        energy_floor = 1.0e-14 * shear_modulus * rest_volumes[element]
        if not np.isfinite(energy) or energy <= energy_floor:
            continue
        constraint = np.sqrt(2.0 * energy)
        lam_trace = lame_lambda * trace
        two_shear = 2.0 * shear_modulus
        p00 = two_shear * e00 + lam_trace
        p11 = two_shear * e11 + lam_trace
        p22 = two_shear * e22 + lam_trace
        p01 = two_shear * e01
        p02 = two_shear * e02
        p12 = two_shear * e12
        p10 = p01
        p20 = p02
        p21 = p12
        volume = rest_volumes[element]

        h00 = volume * (p00 * inv[0, 0] + p01 * inv[0, 1] + p02 * inv[0, 2])
        h01 = volume * (p00 * inv[1, 0] + p01 * inv[1, 1] + p02 * inv[1, 2])
        h02 = volume * (p00 * inv[2, 0] + p01 * inv[2, 1] + p02 * inv[2, 2])
        h10 = volume * (p10 * inv[0, 0] + p11 * inv[0, 1] + p12 * inv[0, 2])
        h11 = volume * (p10 * inv[1, 0] + p11 * inv[1, 1] + p12 * inv[1, 2])
        h12 = volume * (p10 * inv[2, 0] + p11 * inv[2, 1] + p12 * inv[2, 2])
        h20 = volume * (p20 * inv[0, 0] + p21 * inv[0, 1] + p22 * inv[0, 2])
        h21 = volume * (p20 * inv[1, 0] + p21 * inv[1, 1] + p22 * inv[1, 2])
        h22 = volume * (p20 * inv[2, 0] + p21 * inv[2, 1] + p22 * inv[2, 2])

        inverse_constraint = 1.0 / constraint
        g10 = h00 * inverse_constraint
        g11 = h10 * inverse_constraint
        g12 = h20 * inverse_constraint
        g20 = h01 * inverse_constraint
        g21 = h11 * inverse_constraint
        g22 = h21 * inverse_constraint
        g30 = h02 * inverse_constraint
        g31 = h12 * inverse_constraint
        g32 = h22 * inverse_constraint
        g00 = -(g10 + g20 + g30)
        g01 = -(g11 + g21 + g31)
        g02 = -(g12 + g22 + g32)

        denominator = (
            inverse_mass[i0] * (g00 * g00 + g01 * g01 + g02 * g02)
            + inverse_mass[i1] * (g10 * g10 + g11 * g11 + g12 * g12)
            + inverse_mass[i2] * (g20 * g20 + g21 * g21 + g22 * g22)
            + inverse_mass[i3] * (g30 * g30 + g31 * g31 + g32 * g32)
            + compliance_tilde
        )
        if not np.isfinite(denominator) or denominator <= 1.0e-30:
            continue
        delta_lambda = (-constraint - compliance_tilde * lagrange[element]) / denominator
        maximum_correction = correction_fraction * minimum_altitude[element]

        gradients = (
            (i0, g00, g01, g02),
            (i1, g10, g11, g12),
            (i2, g20, g21, g22),
            (i3, g30, g31, g32),
        )
        for node, gx, gy, gz in gradients:
            scale = inverse_mass[node] * delta_lambda
            cx = scale * gx
            cy = scale * gy
            cz = scale * gz
            correction_norm = np.sqrt(cx * cx + cy * cy + cz * cz)
            if correction_norm > maximum_correction and correction_norm > 0.0:
                limiter = maximum_correction / correction_norm
                cx *= limiter
                cy *= limiter
                cz *= limiter
            points[node, 0] += cx
            points[node, 1] += cy
            points[node, 2] += cz
        lagrange[element] += delta_lambda


@njit(cache=True)
def _solve_rest_springs(
    points: np.ndarray,
    rest: np.ndarray,
    inverse_mass: np.ndarray,
    movable: np.ndarray,
    compliance_tilde: float,
    lagrange: np.ndarray,
) -> None:
    count = points.shape[0]
    for index in range(count):
        if not movable[index]:
            continue
        weight = inverse_mass[index]
        if weight <= 0.0:
            continue
        dx = points[index, 0] - rest[index, 0]
        dy = points[index, 1] - rest[index, 1]
        dz = points[index, 2] - rest[index, 2]
        length = np.sqrt(dx * dx + dy * dy + dz * dz)
        if length < 1.0e-15:
            continue
        denominator = weight + compliance_tilde
        if denominator <= 1.0e-30:
            continue
        delta_lambda = (-length - compliance_tilde * lagrange[index]) / denominator
        scale = weight * delta_lambda / length
        points[index, 0] += scale * dx
        points[index, 1] += scale * dy
        points[index, 2] += scale * dz
        lagrange[index] += delta_lambda


def continuum_kwargs(config: dict) -> dict:
    continuum = config["continuum_solver"]
    hold = continuum.get("hold_damping")
    return {
        "energy_compliance": float(continuum.get("energy_compliance", 1.0)),
        "compliance_reference_kpa": float(continuum.get("compliance_reference_kpa", 206.0)),
        "correction_fraction": float(continuum.get("maximum_correction_fraction", 0.1)),
        "load_steps": int(continuum["load_steps"]) if "load_steps" in continuum else None,
        "hold_damping": None if hold is None else float(hold),
        "constrain_axial": bool(continuum.get("constrain_axial", True)),
        "settle_iteration_multiplier": int(
            continuum.get("settle_iteration_multiplier", 2)
        ),
        "settle_step_fraction": float(continuum.get("settle_step_fraction", 1.0)),
        "end_settle_steps": int(continuum.get("end_settle_steps", 16)),
        "end_settle_iterations": int(continuum.get("end_settle_iterations", 32)),
        "constitutive": str(continuum.get("constitutive", "linear_elastic")),
        "force_tolerance": float(continuum.get("force_tolerance", 1.0e-3)),
        "projection_variant": str(continuum.get("projection_variant", "scalar")),
        "linear_solver_relative_tolerance": float(continuum.get("linear_solver_relative_tolerance",1e-8)),
        "linear_solver_max_iterations": int(continuum.get("linear_solver_max_iterations",5000)),
    }


def _apply_pulse_bc(points: np.ndarray, mesh: XPBDMesh, axial: bool) -> None:
    """PULSE FEM과 같이 끝단은 모든 방향, 나머지 벽은 uz=0."""
    points[mesh.fixed_mask] = mesh.rest_points_m[mesh.fixed_mask]
    if axial:
        points[:, 2] = mesh.rest_points_m[:, 2]


def deformation_jacobians(mesh: XPBDMesh, points: np.ndarray) -> np.ndarray:
    p0, p1, p2, p3 = (points[mesh.tets[:, i]] for i in range(4))
    ds = np.stack((p1 - p0, p2 - p0, p3 - p0), axis=2)
    deformation = np.einsum("nij,njk->nik", ds, mesh.dm_inverse)
    return np.linalg.det(deformation)


def _solve_constitutive(
    constitutive: str,
    points: np.ndarray,
    tets: np.ndarray,
    dm_inverse: np.ndarray,
    rest_volumes: np.ndarray,
    minimum_altitude: np.ndarray,
    inverse_mass: np.ndarray,
    shear_modulus: float,
    lame_lambda: float,
    compliance_tilde: float,
    correction_fraction: float,
    lagrange: np.ndarray,
    reverse: bool,
) -> None:
    if constitutive == "linear_elastic":
        _solve_linear_elastic(
            points,
            tets,
            dm_inverse,
            rest_volumes,
            minimum_altitude,
            inverse_mass,
            shear_modulus,
            lame_lambda,
            compliance_tilde,
            correction_fraction,
            lagrange,
            reverse,
        )
        return
    if constitutive != "neo_hookean":
        raise ValueError(f"지원하지 않는 구성식입니다: {constitutive}")
    _solve_stable_neo_hookean(
        points,
        tets,
        dm_inverse,
        rest_volumes,
        minimum_altitude,
        inverse_mass,
        shear_modulus,
        lame_lambda,
        compliance_tilde,
        correction_fraction,
        lagrange,
        reverse,
    )


def run_continuum_xpbd(
    mesh: XPBDMesh,
    modulus_kpa: float,
    pressure_mmhg: float,
    settings: SolverSettings,
    *,
    energy_compliance: float = 1.0,
    compliance_reference_kpa: float = 206.0,
    correction_fraction: float = 0.1,
    load_steps: int | None = None,
    hold_damping: float | None = None,
    constrain_axial: bool = True,
    settle_iteration_multiplier: int = 2,
    settle_step_fraction: float = 1.0,
    end_settle_steps: int = 16,
    end_settle_iterations: int = 32,
    constitutive: str = "linear_elastic",
    force_tolerance: float = 1.0e-3,
    projection_variant: str = "scalar",
    linear_solver_relative_tolerance: float = 1e-8,
    linear_solver_max_iterations: int = 5000,
) -> SolverResult:
    if constitutive == "verified_linear":
        if energy_compliance!=1.0:
            raise ValueError('Verified energy already contains stiffness; energy_compliance must equal 1')
        from .verified_linear import run_pressure
        return run_pressure(mesh, modulus_kpa, pressure_mmhg, settings,
            load_steps=load_steps, constrain_axial=constrain_axial,
            force_tolerance=force_tolerance,projection_variant=projection_variant,
            linear_solver_relative_tolerance=linear_solver_relative_tolerance,
            linear_solver_max_iterations=linear_solver_max_iterations)
    shear, lame_lambda = lame_parameters(modulus_kpa * 1.0e3, settings.poisson_ratio)
    points = mesh.rest_points_m.copy()
    velocity = np.zeros_like(points)
    masses = settings.density_kg_m3 * mesh.node_volumes_m3
    inverse_mass = np.zeros_like(masses)
    movable = (~mesh.fixed_mask) & (masses > 0.0)
    inverse_mass[movable] = 1.0 / masses[movable]
    incremental_pressure = max(
        0.0, pressure_mmhg - settings.baseline_pressure_mmhg
    ) * MMHG_TO_PA
    # Historical empirical double-scaling: E is already present in the energy.
    # Retained for legacy reproduction only; verified_linear never uses this factor.
    reference = max(float(compliance_reference_kpa), 1.0)
    compliance = energy_compliance * (reference / max(float(modulus_kpa), 1.0))
    compliance_tilde = compliance / (settings.dt_seconds * settings.dt_seconds)
    effective_correction = min(1.0, correction_fraction)
    ramp_iterations = settings.iterations
    settle_iterations = ramp_iterations * max(1, int(settle_iteration_multiplier))
    ramp_steps = load_steps if load_steps is not None else max(1, settings.steps // 2)

    if ramp_steps < 1:
        raise ValueError("load_steps는 1 이상이어야 합니다.")
    if ramp_steps >= settings.steps:
        raise ValueError("압력 증가 단계가 전체 단계보다 작아야 평형 유지 구간이 생깁니다.")

    stable_steps = 0
    converged = False
    maximum_step = 0.0
    step_displacement = 0.0
    completed = 0
    started = perf_counter()
    settle_keep = float(hold_damping) if hold_damping is not None else settings.damping
    for step in range(settings.steps):
        previous = points.copy()
        forces = np.zeros_like(points)
        load_fraction = min(1.0, (step + 1) / ramp_steps)
        load_complete = step + 1 >= ramp_steps
        _add_pressure_forces(
            points,
            mesh.pressure_triangles,
            incremental_pressure * load_fraction,
            -1.0,
            forces,
        )
        velocity_keep = settle_keep if load_complete else settings.damping
        velocity[movable] = (
            velocity_keep * velocity[movable]
            + settings.dt_seconds * forces[movable] * inverse_mass[movable, None]
        )
        points[movable] += settings.dt_seconds * velocity[movable]
        _apply_pulse_bc(points, mesh, constrain_axial)

        lagrange = np.zeros(len(mesh.tets), dtype=np.float64)
        iteration_count = settle_iterations if load_complete else ramp_iterations
        for iteration in range(iteration_count):
            _solve_constitutive(
                constitutive,
                points,
                mesh.tets,
                mesh.dm_inverse,
                mesh.tet_rest_volumes_m3,
                mesh.minimum_altitude_m,
                inverse_mass,
                shear,
                lame_lambda,
                compliance_tilde,
                effective_correction,
                lagrange,
                reverse=(step + iteration) % 2 == 1,
            )
            _apply_pulse_bc(points, mesh, constrain_axial)

        if load_complete and 0.0 < settle_step_fraction < 1.0:
            points[movable] = previous[movable] + settle_step_fraction * (
                points[movable] - previous[movable]
            )
            _apply_pulse_bc(points, mesh, constrain_axial)

        velocity[movable] = (points[movable] - previous[movable]) / settings.dt_seconds
        velocity[mesh.fixed_mask] = 0.0
        if constrain_axial:
            velocity[:, 2] = 0.0
        step_displacement = float(np.linalg.norm(points - previous, axis=1).max())
        total_displacement = float(
            np.linalg.norm(points - mesh.rest_points_m, axis=1).max()
        )
        maximum_step = max(maximum_step, step_displacement)
        completed = step + 1
        if not np.isfinite(points).all() or total_displacement > settings.maximum_displacement_m:
            raise FloatingPointError(
                f"연속체 XPBD가 발산했습니다: 최대 변위 {total_displacement * 1e3:.3f} mm"
            )
        if load_complete and step_displacement <= settings.convergence_tolerance_m:
            stable_steps += 1
            if stable_steps >= settings.convergence_window:
                converged = True
                break
        else:
            stable_steps = 0

    equilibrium_m = 2.0e-5
    settle_count = max(0, int(end_settle_steps))
    end_iters = max(1, int(end_settle_iterations))
    stable_eq = 0
    for _ in range(settle_count):
        if converged:
            break
        previous = points.copy()
        forces = np.zeros_like(points)
        _add_pressure_forces(
            points,
            mesh.pressure_triangles,
            incremental_pressure,
            -1.0,
            forces,
        )
        velocity[movable] = (
            settle_keep * velocity[movable]
            + settings.dt_seconds * forces[movable] * inverse_mass[movable, None]
        )
        points[movable] += settings.dt_seconds * velocity[movable]
        _apply_pulse_bc(points, mesh, constrain_axial)
        lagrange = np.zeros(len(mesh.tets), dtype=np.float64)
        for iteration in range(end_iters):
            _solve_constitutive(
                constitutive,
                points,
                mesh.tets,
                mesh.dm_inverse,
                mesh.tet_rest_volumes_m3,
                mesh.minimum_altitude_m,
                inverse_mass,
                shear,
                lame_lambda,
                compliance_tilde,
                effective_correction,
                lagrange,
                reverse=(completed + iteration) % 2 == 1,
            )
            _apply_pulse_bc(points, mesh, constrain_axial)
        velocity[movable] = (points[movable] - previous[movable]) / settings.dt_seconds
        velocity[mesh.fixed_mask] = 0.0
        if constrain_axial:
            velocity[:, 2] = 0.0
        step_displacement = float(np.linalg.norm(points - previous, axis=1).max())
        completed += 1
        if step_displacement <= equilibrium_m:
            stable_eq += 1
            if stable_eq >= 3:
                converged = True
                break
        else:
            stable_eq = 0
        if step_displacement <= settings.convergence_tolerance_m:
            converged = True
            break

    jacobians = deformation_jacobians(mesh, points)
    current_volume = float(np.sum(jacobians * mesh.tet_rest_volumes_m3))
    rest_volume = float(np.sum(mesh.tet_rest_volumes_m3))
    return SolverResult(
        points_m=points,
        elapsed_seconds=perf_counter() - started,
        steps_completed=completed,
        converged=converged,
        maximum_step_m=maximum_step,
        maximum_displacement_m=float(
            np.linalg.norm(points - mesh.rest_points_m, axis=1).max()
        ),
        final_step_m=step_displacement,
        minimum_jacobian=float(jacobians.min()),
        inverted_tets=int(np.count_nonzero(jacobians <= 0.0)),
        relative_volume_change=(current_volume - rest_volume) / rest_volume,
    )
