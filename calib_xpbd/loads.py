"""Pressure loads with the same sign convention as `src.fast_fem_kernels`."""
import numpy as np
from numba import njit


@njit(cache=True)
def pressure_force_into(points, faces, pressure_pa, out):
    out[:] = 0.
    scale = -pressure_pa / 6.
    for t in range(len(faces)):
        i, j, k = faces[t, 0], faces[t, 1], faces[t, 2]
        ax = points[j, 0] - points[i, 0]; ay = points[j, 1] - points[i, 1]; az = points[j, 2] - points[i, 2]
        bx = points[k, 0] - points[i, 0]; by = points[k, 1] - points[i, 1]; bz = points[k, 2] - points[i, 2]
        fx = scale * (ay * bz - az * by); fy = scale * (az * bx - ax * bz); fz = scale * (ax * by - ay * bx)
        for n in (i, j, k):
            out[n, 0] += fx; out[n, 1] += fy; out[n, 2] += fz
    return out


def pressure_force(points, faces, pressure_pa):
    return pressure_force_into(np.ascontiguousarray(points, dtype=np.float64), faces, float(pressure_pa),
                               np.zeros((len(points), 3)))
