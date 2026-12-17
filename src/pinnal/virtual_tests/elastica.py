"""Heavy elastica: a strip clamped horizontally at s = 0, free at s = L, bent by its own
weight. The exact reference for the virtual cantilever test.

theta(s) is the angle below horizontal. The moment at s comes from the weight beyond s,
and differentiating once gives
    B theta'' = -w (L - s) cos(theta),   theta(0) = 0,   theta'(L) = 0
with w = rho_A * g (weight per area) and B the bending rigidity (both per unit width).
Solved by shooting on theta'(0) with fixed-step RK4 and bisection.

ASTM D1388 (Peirce): slide the strip out until the chord from the edge to the tip sits at
41.5 deg below horizontal, then c = L/2 and B = w c^3. Peirce chose 41.5 deg so that
c = L/2 under his approximate solution; `peirce_error` measures how far that is from the
exact elastica.
"""

from __future__ import annotations

import math

import numpy as np

ASTM_ANGLE_DEG = 41.5


def _integrate(L: float, ratio: float, kappa0: float, n: int):
    """RK4 for y = (theta, theta', x, z) with z positive downward. ratio = w/B (1/m^3)."""
    h = L / n

    def f(s, y):
        th, dth, _, _ = y
        return np.array([dth, -ratio * (L - s) * math.cos(th), math.cos(th), math.sin(th)])

    y = np.array([0.0, kappa0, 0.0, 0.0])
    s = 0.0
    for _ in range(n):
        k1 = f(s, y)
        k2 = f(s + h / 2, y + h / 2 * k1)
        k3 = f(s + h / 2, y + h / 2 * k2)
        k4 = f(s + h, y + h * k3)
        y = y + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        s += h
    return y


def solve(L: float, B: float, w: float, n: int = 400) -> dict:
    """Shape of the clamped heavy strip of length L. Returns the tip (x, drop) and chord angle."""
    ratio = w / B
    # theta'(0) is the root curvature. Physical bound: the root moment is at most w L^2 / 2
    # (every element's lever arm is at most its arclength). Keeping the bracket inside it
    # avoids the extra curled-up solutions that exist for long strips.
    lo, hi = 0.0, 0.5 * ratio * L * L
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if _integrate(L, ratio, mid, n)[1] > 0:
            hi = mid
        else:
            lo = mid
    th, _, x, z = _integrate(L, ratio, 0.5 * (lo + hi), n)
    return {"L": L, "root_curvature": 0.5 * (lo + hi), "tip_x": x, "tip_drop": z, "tip_angle": th,
            "chord_angle_deg": math.degrees(math.atan2(z, x))}


def overhang_at_angle(B: float, w: float, angle_deg: float = ASTM_ANGLE_DEG, n: int = 400) -> float:
    """Overhang L at which the edge-to-tip chord makes `angle_deg` with the horizontal.

    The chord angle rises monotonically with L/c0 (c0 = (B/w)^(1/3)): about 7 deg at 1 c0,
    41.5 deg near 2 c0 and 67 deg at 3 c0. The bracket [0.5, 4] c0 covers 1-80 deg."""
    c0 = (B / w) ** (1 / 3)
    lo, hi = 0.5 * c0, 4.0 * c0
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        if solve(mid, B, w, n)["chord_angle_deg"] < angle_deg:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def peirce_error(n: int = 400) -> float:
    """Relative error of ASTM's B = w (L/2)^3 against the exact elastica at 41.5 deg.

    Dimensionless: it doesn't depend on B or w."""
    L = overhang_at_angle(1.0, 1.0, n=n)
    return (L / 2) ** 3 - 1.0
