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


@wp.func
def tension_curve(eps: R, start: int, count: int, keps: wp.array(dtype=R), kT: wp.array(dtype=R)):
    """Piecewise-linear tension T(eps) (N/m), tangent slope and Psi = integral_0^eps T.

    Knots (keps, kT) for one curve live at [start, start+count). The curve passes through
    (0,0), continues with the last slope past the last knot, and is linear with the first
    slope in compression. Mirrors material.tension_eval (tested against it)."""
    s0 = kT[start] / keps[start]
    if eps <= R(0.0):
        return s0 * eps, s0, R(0.5) * s0 * eps * eps
    e_prev = R(0.0)
    t_prev = R(0.0)
    psi = R(0.0)
    T = R(0.0)
    S = s0
    P = R(0.0)
    done = int(0)
    for m in range(count):
        e = keps[start + m]
        t = kT[start + m]
        s = (t - t_prev) / (e - e_prev)
        if done == 0:
            if eps <= e:
                de = eps - e_prev
                T = t_prev + s * de
                S = s
                P = psi + t_prev * de + R(0.5) * s * de * de
                done = 1
            else:
                psi = psi + R(0.5) * (t_prev + t) * (e - e_prev)
                S = s
        e_prev = e
        t_prev = t
    if done == 0:
        de = eps - e_prev
        T = t_prev + S * de
        P = psi + t_prev * de + R(0.5) * S * de * de
    return T, S, P


@wp.func
def curve_spring_force(L: R, rest: R, width: R, start: int, count: int,
                       keps: wp.array(dtype=R), kT: wp.array(dtype=R)):
    """Axial force F = w T(eps) and energy E = w L0 Psi(eps). Shear is angle-based, so it
    adds no tension and needs no correction here."""
    eps = L / rest - R(1.0)
    T, S, P = tension_curve(eps, start, count, keps, kT)
    F = width * T
    E = width * rest * P
    return F, E


@wp.func
def shear_corner(xu: V3, xo: V3, xv: V3):
    """s = e_u_hat . e_v_hat (= sin of the shear angle) and its gradients with respect to the
    course-edge end u, the corner o and the wale-edge end v."""
    eu = xu - xo
    ev = xv - xo
    lu = wp.length(eu)
    lv = wp.length(ev)
    zero = V3(R(0.0), R(0.0), R(0.0))
    if lu < R(1.0e-14) or lv < R(1.0e-14):
        return R(0.0), zero, zero, zero
    uu = eu / lu
    vv = ev / lv
    s = wp.dot(uu, vv)
    gu = (vv - s * uu) / lu
    gv = (uu - s * vv) / lv
    return s, gu, -(gu + gv), gv


@wp.kernel
def shear_forces(
    x: wp.array(dtype=V3),
    corners: wp.array(dtype=wp.vec3i),
    k: wp.array(dtype=R),
    f: wp.array(dtype=V3),
):
    """Angle-based shear, E = k s^2 / 2 per cell corner; f = -k s grad(s)."""
    t = wp.tid()
    c = corners[t]
    s, gu, go, gv = shear_corner(x[c[0]], x[c[1]], x[c[2]])
    m = -k[t] * s
    wp.atomic_add(f, c[0], m * gu)
    wp.atomic_add(f, c[1], m * go)
    wp.atomic_add(f, c[2], m * gv)


@wp.kernel
def coupling_forces(
    x: wp.array(dtype=V3),
    corners: wp.array(dtype=wp.vec3i),
    k: wp.array(dtype=R),
    rest: wp.array(dtype=wp.vec2d),
    f: wp.array(dtype=V3),
):
    """Poisson coupling per cell corner (u, o, v): E = k eps_c eps_w, with eps_c = |x_u - x_o| / L_c - 1
    on the course edge and eps_w = |x_v - x_o| / L_w - 1 on the wale edge.
    dE/dx_u = k eps_w u_hat / L_c,  dE/dx_v = k eps_c v_hat / L_w,  dE/dx_o = -(both);  f = -dE/dx."""
    t = wp.tid()
    c = corners[t]
    eu = x[c[0]] - x[c[1]]
    ev = x[c[2]] - x[c[1]]
    lu = wp.length(eu)
    lv = wp.length(ev)
    if lu < R(1.0e-14) or lv < R(1.0e-14):
        return
    Lc = rest[t][0]
    Lw = rest[t][1]
    ec = lu / Lc - R(1.0)
    ew = lv / Lw - R(1.0)
    gu = (k[t] * ew / Lc) * (eu / lu)
    gv = (k[t] * ec / Lw) * (ev / lv)
    wp.atomic_sub(f, c[0], gu)
    wp.atomic_sub(f, c[2], gv)
    wp.atomic_add(f, c[1], gu + gv)


@wp.kernel
def spring_forces(
    x: wp.array(dtype=V3),
    v: wp.array(dtype=V3),
    pairs: wp.array(dtype=wp.vec2i),
    k: wp.array(dtype=R),
    rest: wp.array(dtype=R),
    damp: wp.array(dtype=R),
    curve: wp.array(dtype=int),
    width: wp.array(dtype=R),
    curve_start: wp.array(dtype=int),
    curve_count: wp.array(dtype=int),
    keps: wp.array(dtype=R),
    kT: wp.array(dtype=R),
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
    elastic = k[s] * (L - rest[s])
    ci = curve[s]
    if ci >= 0:
        F, E = curve_spring_force(L, rest[s], width[s], curve_start[ci], curve_count[ci], keps, kT)
        elastic = F
    mag = elastic + damp[s] * wp.dot(v[a] - v[b], n)
    wp.atomic_sub(f, a, mag * n)
    wp.atomic_add(f, b, mag * n)


@wp.kernel
def line_bend_forces(
    x: wp.array(dtype=V3),
    triples: wp.array(dtype=wp.vec3i),
    k: wp.array(dtype=R),
    f: wp.array(dtype=V3),
):
    """Grid-line bending, E = k (1 - e1_hat . e2_hat) with e1 = b - a, e2 = c - b.

    dE/de1 = -k (e2_hat - c e1_hat) / |e1|,  dE/de2 = -k (e1_hat - c e2_hat) / |e2|,  c = e1_hat . e2_hat.
    Smooth everywhere, including the straight state."""
    t = wp.tid()
    a = triples[t][0]
    b = triples[t][1]
    cc = triples[t][2]
    e1 = x[b] - x[a]
    e2 = x[cc] - x[b]
    l1 = wp.length(e1)
    l2 = wp.length(e2)
    if l1 < R(1.0e-14) or l2 < R(1.0e-14):
        return
    u1 = e1 / l1
    u2 = e2 / l2
    c = wp.dot(u1, u2)
    dE1 = -k[t] * (u2 - c * u1) / l1
    dE2 = -k[t] * (u1 - c * u2) / l2
    # E depends on a via e1 = b - a, on b via +e1 and -e2, on c via e2; f = -dE/dx
    wp.atomic_add(f, a, dE1)
    wp.atomic_sub(f, b, dE1 - dE2)
    wp.atomic_sub(f, cc, dE2)


@wp.kernel
def eval_tension(eps: wp.array(dtype=R), start: int, count: int, keps: wp.array(dtype=R), kT: wp.array(dtype=R),
                 out: wp.array(dtype=wp.vec3d)):
    """Test helper: (T, slope, Psi) at each strain, for checking the kernel against NumPy."""
    i = wp.tid()
    T, S, P = tension_curve(eps[i], start, count, keps, kT)
    out[i] = wp.vec3d(T, S, P)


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
