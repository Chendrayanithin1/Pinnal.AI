"""Poisson coupling (orthotropic membrane term), added 2026-12-16.

What each test pins down:
- closed form: the internal stiffnesses reproduce the free-edge slopes, Maxwell
  reciprocity holds, the energy is positive definite, and nu = 0 changes nothing;
- the coupling forces are exactly minus the gradient of the energy the diagnostics report;
- roller grips (uniform uniaxial state) reproduce the input free-edge curve and narrow by
  (1 - nu eps): the derivation in material.py, checked through the full solver;
- clamped grips narrow less at the ends than in the middle (hourglass) and need a little
  more force than the ideal curve;
- XPBD refuses the coupling instead of silently ignoring it.
"""

from dataclasses import replace

import numpy as np
import pytest

from pinnal.cloth.material import Material, NumericalParams, build_constants, poisson_coupling, tension_eval
from pinnal.cloth.mesh import make_grid
from pinnal.cloth.sim import Scene, Simulator
from pinnal.virtual_tests import stretch

WALE = ((0.10, 20.0), (0.20, 50.0), (0.35, 120.0), (0.60, 400.0))
COURSE = ((0.10, 8.0), (0.25, 25.0), (0.40, 60.0), (0.60, 160.0))
BASE = Material(0.18, 200.0, 80.0, 20.0, 4e-6, 2e-6).with_tension_curves(WALE, COURSE)
NU = 0.6
MAT = replace(BASE, poisson_wale=NU)


def test_closed_form_reciprocity_and_stability():
    S_c, S_w = 80.0, 200.0
    K_c, K_w, lam = poisson_coupling(S_c, S_w, NU)
    # ideal free-edge slopes come back: S = K - lam^2 / K_other
    assert K_w - lam**2 / K_c == pytest.approx(S_w, rel=1e-12)
    assert K_c - lam**2 / K_w == pytest.approx(S_c, rel=1e-12)
    nu_w, nu_c = lam / K_c, lam / K_w
    assert nu_w == pytest.approx(NU)
    assert nu_w / S_w == pytest.approx(nu_c / S_c, rel=1e-12)  # Maxwell reciprocity
    assert lam**2 < K_c * K_w  # positive-definite membrane energy
    assert poisson_coupling(S_c, S_w, 0.0) == (S_c, S_w, 0.0)


def test_too_large_poisson_ratio_is_rejected():
    with pytest.raises(ValueError):
        replace(BASE, poisson_wale=2.0)  # S_c nu^2 = 320 > S_w = 200
    with pytest.raises(ValueError):
        replace(BASE, poisson_wale=-0.1)


def test_nu_zero_leaves_solver_constants_unchanged():
    mesh = make_grid(6, 0.05)
    num = NumericalParams()
    a = build_constants(mesh, BASE, num)
    assert np.all(a.couple_k == 0)
    assert a.curves == [WALE, COURSE]


def test_coupling_forces_are_minus_energy_gradient():
    mesh = make_grid(5, 0.04)
    rng = np.random.default_rng(3)
    x0 = mesh.positions + rng.normal(0, 1.5e-3, mesh.positions.shape)  # strains of a few %
    sim = Simulator(mesh, MAT, NumericalParams(), Scene(gravity=0.0), integrator="semi_implicit", x0=x0)
    f = sim.internal_forces()

    def elastic(x):  # the same energy diagnostics the solver reports
        sim.x.assign(x)
        b = sim.energy()
        return b.stretch + b.bending

    d = 1e-7
    for i in rng.choice(mesh.n_vertices, 6, replace=False):
        for k in range(3):
            xp, xm = x0.copy(), x0.copy()
            xp[i, k] += d
            xm[i, k] -= d
            g = (elastic(xp) - elastic(xm)) / (2 * d)
            assert -g == pytest.approx(f[i, k], rel=1e-5, abs=1e-7)


def _cfg(direction):
    return {"name": "t_membrane", "test": "stretch", "params": "params/fabrics.csv", "direction": direction,
            "h_mm": 10.0, "max_extension_pct": 40, "step_pct": 10}


@pytest.mark.parametrize("direction", ["wale", "course"])
def test_roller_grips_reproduce_free_edge_curve_and_poisson_narrowing(monkeypatch, direction):
    monkeypatch.setattr(stretch, "build_material", lambda cfg: MAT)
    r = stretch.stretch_curve(_cfg(direction), grips="roller")
    assert r["all_settled"]
    T = np.array(r["input_tension_N_per_m"][1:])
    fw = np.array(r["force_per_width_N_per_m"][1:])
    assert np.max(np.abs(fw - T) / T) < 2e-3
    w, ideal = np.array(r["mid_width_mm"]), np.array(r["ideal_width_mm"])
    assert np.max(np.abs(w - ideal)) < 0.05  # mm, out of 50
    nu_expected = NU if direction == "wale" else NU * 80.0 / 200.0
    assert r["poisson_ratio"] == pytest.approx(nu_expected)
    assert w[-1] < w[0] * (1 - 0.9 * nu_expected * 0.40)  # it really narrows: 12 mm (wale), 4.8 mm (course) at 40%


def test_lock_reproduces_internal_law(monkeypatch):
    monkeypatch.setattr(stretch, "build_material", lambda cfg: MAT)
    r = stretch.stretch_curve(_cfg("wale"), grips="lock")
    assert stretch.lock_error(r)["max_rel_err_all"] < 2e-3
    # the internal law is stiffer than the free-edge curve by lam^2/K_c * eps
    assert r["internal_tension_N_per_m"][-1] > r["input_tension_N_per_m"][-1]


def test_clamped_strip_is_an_hourglass_and_slightly_stiffer(monkeypatch):
    monkeypatch.setattr(stretch, "build_material", lambda cfg: MAT)
    r = stretch.stretch_curve(_cfg("wale"), grips="clamped", keep_frames=True)
    assert r["all_settled"]
    fw, T = np.array(r["force_per_width_N_per_m"][1:]), np.array(r["input_tension_N_per_m"][1:])
    assert np.all(fw > T)  # grips stop the ends contracting, so it takes more force
    assert np.all(fw < 1.3 * T)  # ...but gauge/width = 2 keeps the clamp effect modest
    x, mesh = r["_frames"][-1], r["_mesh"]
    y0 = mesh.positions[:, 1]
    width_at = lambda sel: x[sel, 0].max() - x[sel, 0].min()
    ends = width_at(np.isclose(y0, y0.max()))
    middle = width_at(np.isclose(y0, 0.5 * (y0.min() + y0.max()), atol=0.0051))
    assert ends == pytest.approx(50.0e-3)  # clamped edge keeps its width
    assert middle < ends - 5e-3  # the middle necks in


def test_xpbd_refuses_coupling():
    with pytest.raises(NotImplementedError):
        Simulator(make_grid(4, 0.03), MAT, NumericalParams(), Scene(), integrator="xpbd")


def test_internal_knots_match_tension_eval():
    c = build_constants(make_grid(4, 0.03), MAT, NumericalParams())
    K_c, K_w, lam = poisson_coupling(80.0, 200.0, NU)
    e = np.linspace(0.01, 0.6, 30)
    Tw_int = tension_eval(c.curves[0], e)[0]
    assert np.allclose(Tw_int, tension_eval(WALE, e)[0] + lam**2 / K_c * e)
