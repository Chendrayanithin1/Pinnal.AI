"""Wicking model: exact properties of the porous-medium equation it solves."""

import numpy as np
import pytest

from pinnal.water.wicking import WickParams, simulate_drop, simulate_reservoir_edge

ISO = WickParams(D_wale=4e-5, D_course=4e-5, capacity=0.3, m=3.0)
ANISO = WickParams(D_wale=8e-5, D_course=2e-5, capacity=0.3, m=3.0)


def _moments(r):
    """sqrt of the second moments of S along x (course) and y (wale), per frame."""
    n = r.frames.shape[1]
    x = (np.arange(n) - (n - 1) / 2) * r.h
    X, Y = np.meshgrid(x, x, indexing="ij")
    tot = r.frames.sum(axis=(1, 2))
    mx = np.sqrt((r.frames * X**2).sum(axis=(1, 2)) / tot)
    my = np.sqrt((r.frames * Y**2).sum(axis=(1, 2)) / tot)
    return mx, my


def test_mass_is_conserved():
    r = simulate_drop(ANISO, t_end=20, n=61)
    assert np.allclose(r.mass_kg, r.mass_kg[0], rtol=1e-12)
    assert r.frames.min() >= -1e-12 and r.frames.max() <= 1 + 1e-12


def test_isotropic_spread_is_circular():
    r = simulate_drop(ISO, t_end=20, n=81)
    mx, my = _moments(r)
    assert mx[-1] == pytest.approx(my[-1], rel=1e-9)
    assert abs(r.axis_wale_mm[-1] - r.axis_course_mm[-1]) <= 2 * r.h * 1e3


def test_anisotropy_exact_for_linear_diffusion():
    """m = 0 (linear diffusion): variances grow exactly as 2 D t in each direction."""
    lin = WickParams(D_wale=8e-5, D_course=2e-5, capacity=0.3, m=0.0)
    # short run on a large swatch: sigma_wale ~ 22 mm stays far from the no-flux edges at +-100 mm
    r = simulate_drop(lin, t_end=3, n=201, size=0.2, frame_dt=1.0)
    mx, my = _moments(r)
    gx = mx[-1] ** 2 - mx[0] ** 2
    gy = my[-1] ** 2 - my[0] ** 2
    assert gx == pytest.approx(2 * lin.D_course * r.times[-1], rel=0.02)
    assert gy == pytest.approx(2 * lin.D_wale * r.times[-1], rel=0.02)


def test_nonlinear_patch_elongates_toward_sqrt_ratio():
    """m = 3: scaling y by sqrt(Dw/Dc) maps the equation to the isotropic one, so the
    self-similar patch is an ellipse with ratio sqrt(Dw/Dc) = 2. Starting from a circle
    with spreading ~ t^(1/8), the ratio approaches 2 slowly: it must rise monotonically
    and stay below 2."""
    r = simulate_drop(ANISO, t_end=60, n=121)
    mx, my = _moments(r)
    ratio = my / mx
    assert ratio[0] == pytest.approx(1.0, abs=0.02)
    assert np.all(np.diff(ratio) > -1e-9)
    assert 1.3 < ratio[-1] < np.sqrt(ANISO.D_wale / ANISO.D_course)


def test_drop_follows_barenblatt_scaling():
    """Finite drop, porous-medium equation in 2D: radius ~ t^(1/(2m+2)) once the initial
    shape is forgotten (1/8 for m = 3)."""
    r = simulate_drop(ISO, t_end=60, n=121, frame_dt=2.0)
    mx, _ = _moments(r)
    late = r.times > 15
    slope = np.polyfit(np.log(r.times[late]), np.log(mx[late]), 1)[0]
    assert slope == pytest.approx(1 / (2 * ISO.m + 2), rel=0.1)


def test_reservoir_front_advances_as_sqrt_t():
    """From a reservoir, Boltzmann similarity gives a front x ~ sqrt(t) for any D(S)."""
    t, x = simulate_reservoir_edge(ISO, length=0.1, n=401, t_end=20)
    slope = np.polyfit(np.log(t[2:]), np.log(x[2:]), 1)[0]
    assert slope == pytest.approx(0.5, abs=0.03)


def test_spread_converges_with_grid():
    m = [_moments(simulate_drop(ANISO, t_end=30, n=n))[1][-1] for n in (41, 81, 161)]
    assert abs(m[1] - m[2]) < abs(m[0] - m[1])
    assert abs(m[1] - m[2]) / m[2] < 0.02
