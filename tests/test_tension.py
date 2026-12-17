"""Nonlinear tension curves: the law itself, its Warp kernel, both integrators, and the
guarantee that fabrics without curves behave exactly as in Phase 1."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import warp as wp

from pinnal import device as dev
from pinnal.cloth import forces
from pinnal.cloth.energy import hinge_energy, shear_energy, spring_energy, struct_energy
from pinnal.cloth.material import (Material, NumericalParams, build_constants, load_tension_curves, tension_eval,
                                   validate_knots)
from pinnal.cloth.mesh import make_grid
from pinnal.cloth.sim import Scene, Simulator

ROOT = Path(__file__).resolve().parents[1]
D = dev.get_device()
BASE = Material(0.18, 400.0, 150.0, 20.0, 4e-6, 2e-6)
J = ((0.10, 8.0), (0.25, 25.0), (0.40, 60.0), (0.60, 160.0))


def placeholder():
    c = load_tension_curves(ROOT / "params" / "tension_curves.csv", "placeholder_jersey")
    return BASE.with_tension_curves(c["wale"], c["course"])


# ---------------------------------------------------------------- the law
def test_tension_eval_hits_knots_and_is_continuous():
    eps = np.array([k[0] for k in J])
    T, _, _ = tension_eval(J, eps)
    assert np.allclose(T, [k[1] for k in J])
    e = np.linspace(-0.2, 0.9, 2001)
    T, S, P = tension_eval(J, e)
    assert np.all(np.diff(T) > 0)  # strictly increasing, continuous
    assert np.max(np.abs(np.diff(T))) < 1.0
    # Psi' = T (central differences)
    dP = np.gradient(P, e)
    assert np.allclose(dP[1:-1], T[1:-1], rtol=1e-3, atol=1e-6)
    # compression is linear with the first slope; extension continues with the last slope
    assert np.allclose(T[e < 0], 80.0 * e[e < 0])
    assert np.allclose(S[e > 0.6], 500.0)


def test_kernel_matches_numpy():
    eps = np.linspace(-0.3, 1.0, 301)
    out = wp.zeros(len(eps), dtype=wp.vec3d, device=D)
    wp.launch(forces.eval_tension, len(eps), [
        wp.array(eps, dtype=wp.float64, device=D), 0, len(J),
        wp.array([k[0] for k in J], dtype=wp.float64, device=D),
        wp.array([k[1] for k in J], dtype=wp.float64, device=D), out], device=D)
    got = out.numpy()
    T, S, P = tension_eval(J, eps)
    assert np.allclose(got[:, 0], T, rtol=1e-12, atol=1e-12)
    assert np.allclose(got[:, 1], S, rtol=1e-12)
    assert np.allclose(got[:, 2], P, rtol=1e-12, atol=1e-15)


@pytest.mark.parametrize("bad", [
    ((0.1, 8.0), (0.1, 9.0)),        # strain not increasing
    ((0.1, 8.0), (0.2, 7.0)),        # tension decreasing
    ((0.1, 0.0),),                   # zero tension (slope 0)
    ((-0.1, 1.0),),                  # negative strain
    (),                              # no knots
])
def test_invalid_curves_rejected(bad):
    with pytest.raises(ValueError):
        validate_knots(bad, "t")


def test_soft_curves_below_shear_stiffness_are_now_allowed():
    """With angle-based shear, tension no longer needs to exceed G anywhere."""
    validate_knots(((0.1, 1.0), (0.3, 3.0)), "t")  # slopes 10 N/m, below G = 20


def test_material_requires_consistent_small_strain_stiffness():
    with pytest.raises(ValueError):
        replace(BASE, tension_course=J)  # tensile_course=150 but first slope is 80
    m = BASE.with_tension_curves(None, J)
    assert m.tensile_course == pytest.approx(80.0) and m.tension_wale is None


def test_curve_loader(tmp_path):
    c = load_tension_curves(ROOT / "params" / "tension_curves.csv", "placeholder_jersey")
    assert set(c) == {"wale", "course"} and c["course"] == J
    bad = tmp_path / "t.csv"
    bad.write_text("curve_id,direction,strain,tension_N_per_m,source,status\nx,course,0.1,8,,assumed\n")
    with pytest.raises(ValueError):
        load_tension_curves(bad, "x")
    with pytest.raises(KeyError):
        load_tension_curves(ROOT / "params" / "tension_curves.csv", "missing")


# ---------------------------------------------------------------- solver
def _strip(nx=5, ny=9, w=0.02):
    return make_grid(nx, w, ny=ny)


def test_curve_forces_are_minus_energy_gradient():
    m = _strip()
    mat = placeholder()
    sim = Simulator(m, mat, NumericalParams(), Scene(), integrator="semi_implicit", bending="dihedral",
                    dt=1e-5, substeps=1)  # E below uses all hinges, i.e. the dihedral model
    rng = np.random.default_rng(1)
    x = m.positions.copy()
    x[:, 1] *= 1.3  # 30% stretch along the wale, deep into the stiff part of the curve
    x += rng.normal(0, 0.05 * m.h, x.shape)
    sim.set_positions(np.arange(m.n_vertices), x)
    F = sim.internal_forces()
    c = sim.const

    def E(y):  # internal_forces includes dihedral bending, so the energy must too
        return (struct_energy(y, m, c) + shear_energy(y, m, c)
                + hinge_energy(y, m.hinges, c.hinge_k, c.hinge_rest))

    eps = 1e-7 * m.h
    G = np.zeros_like(x)
    for i in range(len(x)):
        for a in range(3):
            xp, xm = x.copy(), x.copy()
            xp[i, a] += eps
            xm[i, a] -= eps
            G[i, a] = (E(xp) - E(xm)) / (2 * eps)
    assert np.abs(F + G).max() <= 1e-5 * np.abs(G).max()


def _one_knot(mat):
    return replace(mat, tension_wale=((0.1, 0.1 * mat.tensile_wale),),
                   tension_course=((0.1, 0.1 * mat.tensile_course),))


@pytest.mark.parametrize("integrator", ["semi_implicit", "xpbd"])
def test_one_knot_curve_reproduces_linear_path(integrator):
    """A one-knot curve is the Phase 1 linear law, sent through the curve code path."""
    m = make_grid(9, 0.1)
    pins = np.array([m.find_vertex(0, 8), m.find_vertex(8, 8)])
    dt, sub = (5e-5, 1) if integrator == "semi_implicit" else (2e-3, 10)
    runs = []
    for mat in (BASE, _one_knot(BASE)):
        sim = Simulator(m, mat, NumericalParams(), Scene(pinned=pins), integrator=integrator, dt=dt, substeps=sub)
        sim.run(200)
        runs.append(sim.positions())
    assert np.abs(runs[0] - runs[1]).max() < 1e-10


def test_set_positions_is_exact_and_clamp_reaction_matches_energy():
    """Affine 22% stretch along the wale: the force the top clamp must apply equals
    dE/dDelta along the affine path (interior nodes are in equilibrium under affine strain).
    22% rather than 20%: a strain exactly on a knot puts the finite difference across the
    stiffness jump."""
    m = _strip()
    mat = placeholder()
    sim = Simulator(m, mat, NumericalParams(), Scene(), integrator="semi_implicit", dt=1e-5, substeps=1)
    y0 = m.positions[:, 1]
    Ly = y0.max() - y0.min()
    top = np.nonzero(np.isclose(y0, y0.max()))[0]

    def affine(delta):
        x = m.positions.copy()
        x[:, 1] = y0.min() + (y0 - y0.min()) * (1 + delta / Ly)
        return x

    delta = 0.22 * Ly
    x = affine(delta)
    sim.set_positions(np.arange(m.n_vertices), x)
    assert np.array_equal(sim.positions(), x)
    reaction = -sim.internal_forces()[top, 1].sum()
    c = sim.const

    def E(d):
        y = affine(d)
        return struct_energy(y, m, c) + shear_energy(y, m, c)

    h = 1e-7
    dE = (E(delta + h) - E(delta - h)) / (2 * h)
    assert reaction == pytest.approx(dE, rel=1e-6)


def test_xpbd_converges_to_semi_implicit_static_stretch():
    """Clamp a strip, stretch the top 30% and let it settle. Semi-implicit Euler reaches the
    true equilibrium. XPBD with one sweep per substep has a steady-state bias: each
    constraint's effective stiffness is k/(1 + k*hs^2*sum(w)), which matters for stiff
    springs. The bias must vanish as hs -> 0, which shows the energy-equivalent curve
    constraint minimises the same energy as the forces."""
    m = _strip(nx=5, ny=9, w=0.02)
    mat = placeholder()
    y0 = m.positions[:, 1]
    bottom = np.nonzero(np.isclose(y0, y0.min()))[0]
    top = np.nonzero(np.isclose(y0, y0.max()))[0]
    Ly = y0.max() - y0.min()
    scene = Scene(pinned=np.concatenate([bottom, top]))
    scene.gravity = 0.0

    def settle(integ, sub):
        sim = Simulator(m, mat, NumericalParams(air_damping=30.0), scene, integrator=integ, dt=2e-3, substeps=sub)
        xt = m.positions[top].copy()
        xt[:, 1] += 0.3 * Ly
        sim.set_positions(top, xt)
        assert sim.run_until_settled(v_tol=1e-6, hold_steps=50, max_time=6.0)
        return sim.positions()

    ref = settle("semi_implicit", 40)
    err = {sub: np.abs(settle("xpbd", sub) - ref).max() for sub in (40, 160)}
    assert err[160] < err[40] / 3  # bias ~ hs^2: 4x smaller step -> much smaller error
    assert err[160] < 1e-3 * Ly


def test_timestep_estimate_uses_stiffest_slope():
    m = _strip()
    lin = Simulator(m, BASE, NumericalParams(), Scene(), integrator="semi_implicit", dt=1.0, substeps=1)
    cur = Simulator(m, placeholder(), NumericalParams(), Scene(), integrator="semi_implicit", dt=1.0, substeps=1)
    # placeholder's stiffest wale slope (1120 N/m) exceeds the linear K_wale (400 N/m)
    assert cur.stable_dt_estimate() < lin.stable_dt_estimate()
