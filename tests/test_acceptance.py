"""Phase 1 acceptance checks (slow). Run with: pytest -m slow

Thresholds are the ones approved in the Phase 1 plan (see NOTES.md).
"""

import numpy as np
import pytest

from pinnal.cloth import acceptance as A

pytestmark = pytest.mark.slow


def test_observed_order_recovers_known_rate():
    h = np.array([1 / 29, 1 / 59, 1 / 89])
    assert A.observed_order(*(1 + 3 * h**2)) == pytest.approx(2.0, abs=1e-6)
    assert A.observed_order(*(1 + 3 * h**1)) == pytest.approx(1.0, abs=1e-6)


@pytest.mark.parametrize("bending", ["dihedral", "springs"])
def test_A1_semi_implicit_undamped_energy_bounded(bending):
    r = A.energy_run("semi_implicit", bending, damped=False)
    assert r["finite"]
    assert r["max_abs_rel_dev"] < 0.05  # |E - E0| / (M g L) < 5% throughout
    assert abs(r["drift_over_run"]) < 0.01  # no secular growth


@pytest.mark.parametrize("integrator", ["semi_implicit", "xpbd"])
def test_A1_damped_energy_non_increasing(integrator):
    r = A.energy_run(integrator, "dihedral", damped=True)
    assert r["finite"]
    assert r["max_rel_rise"] <= 1e-6
    assert r["max_rel_above_E0"] <= 1e-6


def test_A1_xpbd_undamped_energy_bounded():
    r = A.energy_run("xpbd", "dihedral", damped=False)
    assert r["finite"]
    assert r["max_rel_above_E0"] <= 0.01  # XPBD dissipates; it must never gain energy


@pytest.fixture(scope="module")
def reference_runs():
    return {n: A.drape_run(n, *A.REFERENCE) for n in (30, 60, 90)}


def test_A2_reference_drape_converges(reference_runs):
    """Must-pass (decision 2026-12-10): semi-implicit Euler + dihedral bending."""
    assert all(r["settled"] for r in reference_runs.values())
    v = A.convergence_verdict({n: r["drape_coefficient"] for n, r in reference_runs.items()})
    assert v["shrinking"], v
    assert v["within_tol"], v


def test_A2_xpbd_within_3pct_of_reference_at_90(reference_runs):
    x = A.drape_run(90, "xpbd", "dihedral")
    assert x["settled"]
    v = A.xpbd_vs_reference(x["drape_coefficient"], reference_runs[90]["drape_coefficient"])
    assert v["pass"], v


def test_A3_xpbd_bounded_at_large_steps():
    """XPBD never diverges, even at single substeps where it is inaccurate."""
    rows = A.xpbd_large_step_check(30, hs_values=(1e-3, 5e-3, 1 / 60), sim_time=0.3)
    assert all(r["bounded"] for r in rows), rows


def test_A3_semi_implicit_dt_estimate_is_conservative():
    r = A.dt_critical(30, "dihedral", iters=5)
    # the Gershgorin estimate must not overstate the stable step
    assert r["ratio"] >= 0.9
