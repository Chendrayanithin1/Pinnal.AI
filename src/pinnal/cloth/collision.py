"""Contact with a sphere, a disc and the cloth itself.

Contacts are resolved by projecting positions out of the obstacle (offset by the cloth
collision thickness), with Coulomb friction. Two response flavours share the geometry:

- velocity form (semi-implicit Euler): push x out, remove the approaching normal
  velocity, reduce tangential velocity by mu * |delta v_n|.
- position form (XPBD): push x out, then cancel tangential displacement since the start
  of the substep up to mu * penetration (static friction), else scale it down (kinetic).

The disc is a solid cylinder (radius R, top at z_top, bottom at z_top - disc_thickness).
The distance to its closest point automatically rounds the rim, which is the edge the
Cusick specimen folds over.

Self-collision is particle-particle with a hash grid: pairs closer than the collision
radius are pushed apart (Jacobi, mass-weighted). Particles within two grid rings of each
other are skipped, since the springs already handle them. This is deliberately basic: it
does not stop edges passing through each other.
"""

from __future__ import annotations

import warp as wp

R = wp.float64
V3 = wp.vec3d


@wp.func
def sphere_contact(p: V3, center: V3, radius: R, offset: R):
    d = p - center
    L = wp.length(d)
    n = V3(R(0.0), R(0.0), R(1.0))
    if L > R(1.0e-14):
        n = d / L
    return radius + offset - L, n


@wp.func
def disc_contact(p: V3, center_top: V3, radius: R, disc_thickness: R, offset: R):
    """Penetration depth (>0 means contact) and outward normal for a solid disc."""
    z_top = center_top[2]
    z_bot = z_top - disc_thickness
    rx = p[0] - center_top[0]
    ry = p[1] - center_top[1]
    r = wp.sqrt(rx * rx + ry * ry)
    inside_r = r <= radius
    inside_z = p[2] <= z_top and p[2] >= z_bot
    if inside_r and inside_z:
        # inside the solid: leave through the nearest face
        to_top = z_top - p[2]
        to_side = radius - r
        if to_top <= to_side:
            return to_top + offset, V3(R(0.0), R(0.0), R(1.0))
        if r > R(1.0e-14):
            return to_side + offset, V3(rx / r, ry / r, R(0.0))
        return to_top + offset, V3(R(0.0), R(0.0), R(1.0))
    # outside: closest point on the cylinder
    qr = wp.min(r, radius)
    qx = center_top[0]
    qy = center_top[1]
    if r > R(1.0e-14):
        qx = center_top[0] + rx / r * qr
        qy = center_top[1] + ry / r * qr
    qz = wp.clamp(p[2], z_bot, z_top)
    d = p - V3(qx, qy, qz)
    L = wp.length(d)
    if L < R(1.0e-14):
        return offset, V3(R(0.0), R(0.0), R(1.0))
    return offset - L, d / L


@wp.func
def respond_velocity(x: V3, v: V3, depth: R, n: V3, mu: R):
    x_new = x + depth * n
    vn = wp.dot(v, n)
    if vn >= R(0.0):
        return x_new, v
    vt = v - vn * n
    lt = wp.length(vt)
    scale = R(0.0)
    if lt > R(1.0e-14):
        scale = wp.max(R(0.0), R(1.0) - mu * (-vn) / lt)
    return x_new, vt * scale


@wp.func
def respond_position(x: V3, x_prev: V3, depth: R, n: V3, mu: R):
    x_new = x + depth * n
    dx = x_new - x_prev
    dxt = dx - wp.dot(dx, n) * n
    lt = wp.length(dxt)
    if lt <= mu * depth:
        return x_new - dxt
    return x_new - dxt * (mu * depth / lt)


@wp.kernel
def sphere_velocity(
    x: wp.array(dtype=V3), v: wp.array(dtype=V3), inv_mass: wp.array(dtype=R),
    center: V3, radius: R, offset: R, mu: R,
):
    i = wp.tid()
    if inv_mass[i] == R(0.0):
        return
    depth, n = sphere_contact(x[i], center, radius, offset)
    if depth > R(0.0):
        xn, vn = respond_velocity(x[i], v[i], depth, n, mu)
        x[i] = xn
        v[i] = vn


@wp.kernel
def sphere_position(
    x: wp.array(dtype=V3), x_prev: wp.array(dtype=V3), inv_mass: wp.array(dtype=R),
    center: V3, radius: R, offset: R, mu: R,
):
    i = wp.tid()
    if inv_mass[i] == R(0.0):
        return
    depth, n = sphere_contact(x[i], center, radius, offset)
    if depth > R(0.0):
        x[i] = respond_position(x[i], x_prev[i], depth, n, mu)


@wp.kernel
def disc_velocity(
    x: wp.array(dtype=V3), v: wp.array(dtype=V3), inv_mass: wp.array(dtype=R),
    center_top: V3, radius: R, disc_thickness: R, offset: R, mu: R,
):
    i = wp.tid()
    if inv_mass[i] == R(0.0):
        return
    depth, n = disc_contact(x[i], center_top, radius, disc_thickness, offset)
    if depth > R(0.0):
        xn, vn = respond_velocity(x[i], v[i], depth, n, mu)
        x[i] = xn
        v[i] = vn


@wp.kernel
def disc_position(
    x: wp.array(dtype=V3), x_prev: wp.array(dtype=V3), inv_mass: wp.array(dtype=R),
    center_top: V3, radius: R, disc_thickness: R, offset: R, mu: R,
):
    i = wp.tid()
    if inv_mass[i] == R(0.0):
        return
    depth, n = disc_contact(x[i], center_top, radius, disc_thickness, offset)
    if depth > R(0.0):
        x[i] = respond_position(x[i], x_prev[i], depth, n, mu)


@wp.kernel
def to_float32(x: wp.array(dtype=V3), out: wp.array(dtype=wp.vec3)):
    i = wp.tid()
    out[i] = wp.vec3(wp.float32(x[i][0]), wp.float32(x[i][1]), wp.float32(x[i][2]))


@wp.kernel
def self_collide(
    grid: wp.uint64,
    x32: wp.array(dtype=wp.vec3),
    x: wp.array(dtype=V3),
    v: wp.array(dtype=V3),
    inv_mass: wp.array(dtype=R),
    grid_ij: wp.array(dtype=wp.vec2i),
    radius: R,
    rings: int,
    dx: wp.array(dtype=V3),
    dv: wp.array(dtype=V3),
):
    i = wp.tid()
    wi = inv_mass[i]
    if wi == R(0.0):
        return
    gi = grid_ij[i]
    query = wp.hash_grid_query(grid, x32[i], wp.float32(radius))
    j = int(0)
    corr = V3(R(0.0), R(0.0), R(0.0))
    vel = V3(R(0.0), R(0.0), R(0.0))
    while wp.hash_grid_query_next(query, j):
        if j == i:
            continue
        gj = grid_ij[j]
        if wp.abs(gi[0] - gj[0]) <= rings and wp.abs(gi[1] - gj[1]) <= rings:
            continue
        d = x[i] - x[j]
        L = wp.length(d)
        if L >= radius or L < R(1.0e-14):
            continue
        n = d / L
        share = wi / (wi + inv_mass[j])
        corr = corr + share * (radius - L) * n
        vn = wp.dot(v[i] - v[j], n)
        if vn < R(0.0):
            vel = vel - share * vn * n
    dx[i] = corr
    dv[i] = vel


@wp.kernel
def apply_delta(x: wp.array(dtype=V3), dx: wp.array(dtype=V3)):
    i = wp.tid()
    x[i] = x[i] + dx[i]
