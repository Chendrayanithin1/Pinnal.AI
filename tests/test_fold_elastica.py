"""Fold counter (Cusick nodes) and the heavy-elastica reference (cantilever)."""

import math

import numpy as np
import pytest

from pinnal.cloth.metrics import count_peaks, fold_count, outline_radius
from pinnal.cloth.mesh import make_grid
from pinnal.virtual_tests import elastica

THETA = np.linspace(-np.pi, np.pi, 360, endpoint=False)


@pytest.mark.parametrize("k", [5, 6, 7, 8, 9, 10])
def test_count_peaks_on_lobed_outline(k):
    r = 0.12 + 0.015 * np.cos(k * THETA + 0.3)
    assert count_peaks(r) == k


def test_count_peaks_ignores_small_wiggles_and_circles():
    rng = np.random.default_rng(0)
    r = 0.12 + 0.015 * np.cos(8 * THETA) + 0.0005 * rng.standard_normal(360)
    assert count_peaks(r) == 8
    assert count_peaks(np.full(360, 0.1)) == 0


def test_fold_count_on_a_star_shaped_mesh():
    """Warp a disc mesh radially into a 7-lobed star and count its folds from the shadow."""
    m = make_grid(61, 0.3, disc_radius=0.15)
    x = m.positions.copy()
    th = np.arctan2(x[:, 1], x[:, 0])
    r = np.hypot(x[:, 0], x[:, 1])
    scale = 0.8 + 0.12 * np.cos(7 * th)
    x[:, 0] *= scale
    x[:, 1] *= scale
    assert fold_count(x, m) == 7
    out = outline_radius(x, m.triangles)
    assert out.max() == pytest.approx(0.15 * 0.92, rel=0.03)


def test_elastica_small_deflection_matches_linear_beam():
    B, w, L = 1.0, 1.0, 0.05
    r = elastica.solve(L, B, w)
    assert r["tip_drop"] == pytest.approx(w * L**4 / (8 * B), rel=1e-6)


def test_elastica_is_scale_invariant():
    """The chord angle depends only on L / (B/w)^(1/3)."""
    a = elastica.solve(2.0, 1.0, 1.0)["chord_angle_deg"]
    B, w = 4e-6, 0.18 * 9.81
    c0 = (B / w) ** (1 / 3)
    b = elastica.solve(2.0 * c0, B, w)["chord_angle_deg"]
    assert a == pytest.approx(b, abs=1e-9)
    assert a == pytest.approx(41.5, abs=0.1)  # Peirce's 41.5 deg sits at L = 2 c0


@pytest.mark.slow
def test_peirce_formula_error_is_tiny():
    """ASTM D1388's B = w (L/2)^3 at 41.5 deg against the exact elastica."""
    assert abs(elastica.peirce_error()) < 1e-3
