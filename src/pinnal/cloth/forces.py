"""Warp kernels for elastic forces (used by the semi-implicit integrator) and the shared
dihedral-angle function (also used by XPBD).

All kernels are float64. Springs carry a dashpot along the spring axis:
    f_a = -[k (|d| - L) + c (v_a - v_b).d_hat] d_hat,   d = x_a - x_b
Hinges: E = 0.5 k (theta - theta0)^2, f_i = -k (theta - theta0) dtheta/dx_i.
"""

from __future__ import annotations

import warp as wp

R = wp.float64
V3 = wp.vec3d


@wp.func
def dihedral(x0: V3, x1: V3, x2: V3, x3: V3):
    """Signed bending angle across edge x0->x1 and its gradient w.r.t. the four vertices.

    Tri 1 is (x0, x1, x2), tri 2 is (x1, x0, x3), both counter-clockwise. The closed-form
    gradient is Bridson et al. 2003; the sign convention was checked by finite differences.
    Degenerate triangles return zero angle and zero gradient.
    """
    n1 = wp.cross(x2 - x0, x2 - x1)
    n2 = wp.cross(x3 - x1, x3 - x0)
    e = x1 - x0
    le = wp.length(e)
    n1s = wp.dot(n1, n1)
    n2s = wp.dot(n2, n2)
    zero = V3(R(0.0), R(0.0), R(0.0))
    if le < R(1.0e-14) or n1s < R(1.0e-28) or n2s < R(1.0e-28):
        return R(0.0), zero, zero, zero, zero
    e_hat = e / le
    theta = wp.atan2(wp.dot(wp.cross(n2, n1), e_hat), wp.dot(n1, n2))
    a = n1 / n1s
    b = n2 / n2s
    g2 = le * a
    g3 = le * b
    g0 = (wp.dot(x2 - x1, e) / le) * a + (wp.dot(x3 - x1, e) / le) * b
    g1 = -(wp.dot(x2 - x0, e) / le) * a - (wp.dot(x3 - x0, e) / le) * b
    return theta, g0, g1, g2, g3


@wp.kernel
def spring_forces(
    x: wp.array(dtype=V3),
    v: wp.array(dtype=V3),
    pairs: wp.array(dtype=wp.vec2i),
    k: wp.array(dtype=R),
    rest: wp.array(dtype=R),
    damp: wp.array(dtype=R),
    f: wp.array(dtype=V3),
):
    s = wp.tid()
    a = pairs[s][0]
    b = pairs[s][1]
    d = x[a] - x[b]
    L = wp.length(d)
    if L < R(1.0e-14):
        return
    n = d / L
    mag = k[s] * (L - rest[s]) + damp[s] * wp.dot(v[a] - v[b], n)
    wp.atomic_sub(f, a, mag * n)
    wp.atomic_add(f, b, mag * n)


@wp.kernel
def hinge_forces(
    x: wp.array(dtype=V3),
    hinges: wp.array(dtype=wp.vec4i),
    k: wp.array(dtype=R),
    rest: wp.array(dtype=R),
    f: wp.array(dtype=V3),
):
    e = wp.tid()
    h = hinges[e]
    theta, g0, g1, g2, g3 = dihedral(x[h[0]], x[h[1]], x[h[2]], x[h[3]])
    s = -k[e] * (theta - rest[e])
    wp.atomic_add(f, h[0], s * g0)
    wp.atomic_add(f, h[1], s * g1)
    wp.atomic_add(f, h[2], s * g2)
    wp.atomic_add(f, h[3], s * g3)
