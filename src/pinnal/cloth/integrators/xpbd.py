"""XPBD (Macklin et al. 2016) with small substeps and one iteration per substep
(Macklin et al. 2019).

Per substep of length hs:
    predict    v += hs*g, v *= (1 - c_air*hs), x_prev = x, x += hs*v
    project    each constraint C with compliance alpha = 1/k (alpha_t = alpha/hs^2) and
               constraint damping gamma = c/(k hs), the same dashpot c as the
               semi-implicit springs:
                   dlambda = (-C - gamma * gradC.(x - x_prev)) / ((1+gamma) sum w|gradC|^2 + alpha_t)
    contacts   sphere / disc / self, position form
    velocity   v = (x - x_prev)/hs

Lambda is reset every substep (one iteration), so the alpha_t*lambda term drops out.

Parallel Gauss-Seidel: constraints are greedily graph-coloured so no two constraints in
a colour share a particle. Each colour is one kernel launch with plain writes. Colouring
uses a fixed order, so results are deterministic.
"""

from __future__ import annotations

import numpy as np
import warp as wp

from ..forces import dihedral

R = wp.float64
V3 = wp.vec3d


def greedy_color(constraints: np.ndarray) -> np.ndarray:
    """Colour constraints (rows of vertex indices) so that no colour shares a vertex."""
    if len(constraints) == 0:
        return np.zeros(0, np.int64)
    n_vert = int(constraints.max()) + 1
    used = [0] * n_vert  # bitmask of colours already touching each vertex
    colors = np.empty(len(constraints), np.int64)
    for ci, row in enumerate(constraints.tolist()):
        mask = 0
        for vtx in row:
            mask |= used[vtx]
        c = 0
        while mask >> c & 1:
            c += 1
        colors[ci] = c
        bit = 1 << c
        for vtx in row:
            used[vtx] |= bit
    return colors


def color_order(colors: np.ndarray) -> tuple[np.ndarray, list[tuple[int, int]]]:
    """Stable permutation grouping constraints by colour, plus (offset, count) per colour."""
    order = np.argsort(colors, kind="stable")
    counts = np.bincount(colors) if len(colors) else np.zeros(0, np.int64)
    offsets = np.concatenate([[0], np.cumsum(counts)[:-1]]) if len(counts) else []
    return order, [(int(o), int(c)) for o, c in zip(offsets, counts) if c > 0]


@wp.kernel
def predict(
    x: wp.array(dtype=V3), v: wp.array(dtype=V3), x_prev: wp.array(dtype=V3),
    inv_mass: wp.array(dtype=R), gravity: V3, air_damping: R, hs: R,
):
    i = wp.tid()
    x_prev[i] = x[i]
    if inv_mass[i] == R(0.0):
        v[i] = V3(R(0.0), R(0.0), R(0.0))
        return
    vi = (v[i] + hs * gravity) * (R(1.0) - air_damping * hs)
    v[i] = vi
    x[i] = x[i] + hs * vi


@wp.kernel
def solve_springs(
    x: wp.array(dtype=V3), x_prev: wp.array(dtype=V3), inv_mass: wp.array(dtype=R),
    pairs: wp.array(dtype=wp.vec2i), k: wp.array(dtype=R), rest: wp.array(dtype=R),
    damp: wp.array(dtype=R), offset: int, hs: R,
):
    s = wp.tid() + offset
    a = pairs[s][0]
    b = pairs[s][1]
    wa = inv_mass[a]
    wb = inv_mass[b]
    wsum = wa + wb
    if wsum == R(0.0):
        return
    d = x[a] - x[b]
    L = wp.length(d)
    if L < R(1.0e-14):
        return
    n = d / L
    C = L - rest[s]
    alpha_t = R(1.0) / (k[s] * hs * hs)
    gamma = damp[s] / (k[s] * hs)
    gdx = wp.dot(n, (x[a] - x_prev[a]) - (x[b] - x_prev[b]))
    dl = (-C - gamma * gdx) / ((R(1.0) + gamma) * wsum + alpha_t)
    x[a] = x[a] + wa * dl * n
    x[b] = x[b] - wb * dl * n


@wp.kernel
def solve_hinges(
    x: wp.array(dtype=V3), inv_mass: wp.array(dtype=R),
    hinges: wp.array(dtype=wp.vec4i), k: wp.array(dtype=R), rest: wp.array(dtype=R),
    offset: int, hs: R,
):
    e = wp.tid() + offset
    h = hinges[e]
    theta, g0, g1, g2, g3 = dihedral(x[h[0]], x[h[1]], x[h[2]], x[h[3]])
    w0 = inv_mass[h[0]]
    w1 = inv_mass[h[1]]
    w2 = inv_mass[h[2]]
    w3 = inv_mass[h[3]]
    denom = w0 * wp.dot(g0, g0) + w1 * wp.dot(g1, g1) + w2 * wp.dot(g2, g2) + w3 * wp.dot(g3, g3)
    alpha_t = R(1.0) / (k[e] * hs * hs)
    if denom + alpha_t < R(1.0e-30):
        return
    dl = -(theta - rest[e]) / (denom + alpha_t)
    x[h[0]] = x[h[0]] + w0 * dl * g0
    x[h[1]] = x[h[1]] + w1 * dl * g1
    x[h[2]] = x[h[2]] + w2 * dl * g2
    x[h[3]] = x[h[3]] + w3 * dl * g3


@wp.kernel
def update_velocity(x: wp.array(dtype=V3), x_prev: wp.array(dtype=V3), v: wp.array(dtype=V3), hs: R):
    i = wp.tid()
    v[i] = (x[i] - x_prev[i]) / hs
