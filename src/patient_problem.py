"""Single engineering problem definition shared by patient FEM and XPBD.

This is a matched linear baseline, not an assertion of PULSE or clinical
equivalence. Global Z restraint is an explicit engineering assumption.
"""
from dataclasses import dataclass, asdict
import hashlib
import json
import numpy as np
from .verified_linear import prepare
from .vtk_loader import MMHG_TO_PA
from .xpbd_solver import _add_pressure_forces


@dataclass(frozen=True)
class PatientProblem:
    young_pa: float = 206000.0
    poisson: float = .45
    density_kg_m3: float = 1000.0
    pressure_increment_mmhg: float = 10.0
    dt_seconds: float = 1e-4
    pressure_sign: float = -1.0
    constitutive: str = 'linear_small_strain'
    pressure_mode: str = 'fixed_reference_area_dead_load'
    boundary_mode: str = 'end_xyz_fixed_and_all_nodes_z_fixed'
    initial_stress: str = 'zero'

    def __post_init__(self):
        supported = {'constitutive':'linear_small_strain',
                     'pressure_mode':'fixed_reference_area_dead_load',
                     'initial_stress':'zero'}
        for name, expected in supported.items():
            if getattr(self, name) != expected:
                raise ValueError(f'{name} is not implemented: {getattr(self, name)}')
        if self.boundary_mode not in ('end_xyz_fixed_and_all_nodes_z_fixed','end_xyz_fixed'):
            raise ValueError(f'boundary_mode is not implemented: {self.boundary_mode}')
        values = (self.young_pa, self.poisson, self.density_kg_m3,
                  self.pressure_increment_mmhg, self.dt_seconds, self.pressure_sign)
        if not np.isfinite(values).all() or self.young_pa<=0 or self.density_kg_m3<=0 or not -1<self.poisson<.5:
            raise ValueError('Invalid material parameters')
        if self.pressure_increment_mmhg<0 or self.dt_seconds<=0 or self.pressure_sign not in (-1.,1.):
            raise ValueError('Invalid loading or time step')

    def build(self, mesh):
        fixed = np.repeat(mesh.fixed_mask[:, None], 3, axis=1)
        if self.boundary_mode=='end_xyz_fixed_and_all_nodes_z_fixed':fixed[:, 2] = True
        system = prepare(mesh.rest_points_m, mesh.tets, self.young_pa,
                         self.poisson, self.density_kg_m3, fixed)
        force = np.zeros_like(mesh.rest_points_m)
        _add_pressure_forces(mesh.rest_points_m, mesh.pressure_triangles,
                             self.pressure_increment_mmhg * MMHG_TO_PA,
                             self.pressure_sign, force)
        # Fingerprint actual shared arrays as well as parameters. Comparison
        # consumers must not combine results from different signatures.
        digest = hashlib.sha256(json.dumps(asdict(self), sort_keys=True).encode())
        for value in (mesh.rest_points_m, mesh.tets, mesh.pressure_triangles, fixed, force):
            array = np.ascontiguousarray(value)
            digest.update(str((array.shape, array.dtype.str)).encode())
            digest.update(array.tobytes())
        contract = {'schema': 1, 'parameters': asdict(self),
                    'problem_sha256': digest.hexdigest(),
                    'same_problem_for_FEM_and_XPBD': True,
                    'clinical_validation': False, 'PULSE_equivalence': False,
                    'research_objective': 'FEM accuracy versus runtime for pulmonary artery interaction'}
        return system, force, contract


PATIENT_BASELINE = PatientProblem()
