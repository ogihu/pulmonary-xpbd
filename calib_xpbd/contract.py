"""Physics contract v2 shared verbatim by the FEM reference and every XPBD variant."""
from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass, field

MMHG_TO_PA = 133.322368


@dataclass(frozen=True)
class PhysicsContract:
    material: str = 'StVK'
    young_kpa_grid: tuple = (206, 268, 350, 680, 1640)
    poisson: float = 0.45
    density_kg_m3: float = 1000.0
    pressure_increments_mmhg: tuple = (10, 20, 25)
    pressure_load: str = 'follower'
    boundary: str = 'ends_only_fixed'
    mass: str = 'lumped_quarter_volume'
    frame_dt_s: float = 1 / 240
    velocity_decay_rate_per_s: float = 5.0
    prestress: bool = False
    monitor_minimum_jacobian: bool = True
    linear_variant_load: str = 'dead_reference_area'
    notes: tuple = field(default=(
        'E values are engineering grid points, not fitted tissue properties',
        'compliance scale c multiplies alpha for every row; c=1 is the uncalibrated physics',
        'calibrated c is a numerical coefficient for one budget, never a tissue stiffness',
    ))

    def retention(self, dt: float) -> float:
        return math.exp(-self.velocity_decay_rate_per_s * dt)

    def pressure_pa(self, mmhg: float) -> float:
        return float(mmhg) * MMHG_TO_PA

    def to_dict(self) -> dict:
        return asdict(self)

    def digest(self) -> str:
        return hashlib.sha256(json.dumps(self.to_dict(), sort_keys=True).encode()).hexdigest()


CONTRACT = PhysicsContract()


def code_digest() -> dict:
    """SHA-256 of every calib_xpbd source file, recorded in each result for provenance."""
    from . import HERE
    files = sorted(p for p in HERE.rglob('*.py') if '.numba_cache' not in p.parts)
    combined = hashlib.sha256()
    per_file = {}
    for path in files:
        data = path.read_bytes()
        name = path.relative_to(HERE).as_posix()
        per_file[name] = hashlib.sha256(data).hexdigest()
        combined.update(name.encode()); combined.update(data)
    return {'combined': combined.hexdigest(), 'files': per_file}
