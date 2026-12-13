"""Semi-implicit (symplectic) Euler.

    v <- v + dt * (f/m + g - c_air v)
    x <- x + dt * v

Symplectic for the conservative part, so with no damping the energy oscillates around
its initial value instead of drifting. It is explicit in the stiffness, so it is only
stable for dt < 2 / omega_max, where omega_max^2 <= 2 * max_i(sum_j k_ij) / m_i
(Gershgorin bound on M^-1 K; tight for a 1D chain).
"""

from __future__ import annotations

import warp as wp

R = wp.float64
V3 = wp.vec3d


@wp.kernel
def integrate(
    x: wp.array(dtype=V3),
    v: wp.array(dtype=V3),
    f: wp.array(dtype=V3),
    inv_mass: wp.array(dtype=R),
    gravity: V3,
    air_damping: R,
    dt: R,
):
    i = wp.tid()
    w = inv_mass[i]
    if w == R(0.0):
        v[i] = V3(R(0.0), R(0.0), R(0.0))
        return
    a = f[i] * w + gravity - air_damping * v[i]
    v[i] = v[i] + dt * a
    x[i] = x[i] + dt * v[i]
