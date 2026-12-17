"""Grid-line bending (+ diagonal twist hinges): the Phase 2 default bending model."""

import numpy as np
import pytest

from pinnal.cloth.energy import hinge_energy, line_energy, shear_energy, struct_energy
from pinnal.cloth.material import Material, NumericalParams, build_constants
from pinnal.cloth.mesh import DIAGONAL, make_grid
from pinnal.cloth.sim import Scene, Simulator

MAT = Material(0.18, 400.0, 150.0, 20.0, 4e-6, 2e-6)
NUM = NumericalParams()


def _lines(m, c, x):
    return line_energy(x, m.bend[:, 0], m.bend_mid, m.bend[:, 1], c.line_k)


@pytest.mark.parametrize("n", [11, 21, 41])
@pytest.mark.parametrize("axis", ["wale", "course"])
def test_line_bending_cylinder_matches_plate(n, axis):
    L, kappa = 0.2, 5.0
    m = make_grid(n, L)
    c = build_constants(m, MAT, NUM)
    x = m.positions.copy()
    R = 1 / kappa
    k = 1 if axis == "wale" else 0
    phi = x[:, k] / R
    x[:, k], x[:, 2] = R * np.sin(phi), R * (1 - np.cos(phi))
    B = MAT.bending_wale if axis == "wale" else MAT.bending_course
    # each line has (L-h)/h interior triples with turn angle kappa*h; the lines' tributary
    # widths sum to L, so E = B L (L-h) (1 - cos(kappa h)) / h^2 exactly
    E = _lines(m, c, x)
    expected = B * L * (L - m.h) / m.h**2 * (1 - np.cos(kappa * m.h))
    assert E == pytest.approx(expected, rel=1e-9)
    assert E == pytest.approx(0.5 * B * kappa**2 * L * (L - m.h), rel=2e-3)  # = plate energy


def test_twist_is_carried_by_diagonal_hinges_only():
    m = make_grid(11, 0.1)
    c = build_constants(m, MAT, NUM)
    x = m.positions.copy()
    x[:, 2] = 2.0 * x[:, 0] * x[:, 1]  # z = c x y: every grid line stays straight
    assert _lines(m, c, x) == pytest.approx(0.0, abs=1e-18)
    diag = m.hinge_dir == DIAGONAL
    assert hinge_energy(x, m.hinges[diag], c.hinge_k[diag], c.hinge_rest[diag]) > 0


def test_mesh_scale_zigzag_is_penalised():
    """The mode that made dihedral bending soft: cells folding along their diagonals.
    Any z-zigzag shows up as curvature along a grid line."""
    m = make_grid(11, 0.1)
    c = build_constants(m, MAT, NUM)
    x = m.positions.copy()
    x[:, 2] = 1e-4 * (-1.0) ** (m.grid_ij[:, 0] + m.grid_ij[:, 1])  # checkerboard
    assert _lines(m, c, x) > 1e-3 * hinge_energy(x, m.hinges, c.hinge_k, c.hinge_rest)


def test_line_forces_are_minus_energy_gradient():
    m = make_grid(5, 0.04)
    sim = Simulator(m, MAT, NUM, Scene(), integrator="semi_implicit", bending="lines", dt=1e-5, substeps=1)
    rng = np.random.default_rng(3)
    x = m.positions + rng.normal(0, 0.3 * m.h, m.positions.shape)
    sim.set_positions(np.arange(m.n_vertices), x)
    F = sim.internal_forces()
    c = sim.const
    diag = m.hinge_dir == DIAGONAL

    def E(y):
        return (struct_energy(y, m, c) + shear_energy(y, m, c) + _lines(m, c, y)
                + hinge_energy(y, m.hinges[diag], c.hinge_k[diag], c.hinge_rest[diag]))

    eps = 1e-7 * m.h
    G = np.zeros_like(x)
    for i in range(len(x)):
        for a in range(3):
            xp, xm = x.copy(), x.copy()
            xp[i, a] += eps
            xm[i, a] -= eps
            G[i, a] = (E(xp) - E(xm)) / (2 * eps)
    assert np.abs(F + G).max() <= 1e-5 * np.abs(G).max()


def test_energy_breakdown_uses_lines():
    m = make_grid(9, 0.1)
    sim = Simulator(m, MAT, NUM, Scene(), integrator="semi_implicit", bending="lines", dt=1e-5)
    x = m.positions.copy()
    x[:, 2] = 0.5 * x[:, 1] ** 2
    sim.set_positions(np.arange(m.n_vertices), x)
    c = sim.const
    diag = m.hinge_dir == DIAGONAL
    expect = _lines(m, c, x) + hinge_energy(x, m.hinges[diag], c.hinge_k[diag], c.hinge_rest[diag])
    assert sim.energy().bending == pytest.approx(expect)


def test_xpbd_lines_converge_to_semi_implicit_cantilever():
    """Small clamped strip under gravity: XPBD's line constraint must reach the
    semi-implicit equilibrium as the substep shrinks (same energy, see solve_lines)."""
    m = make_grid(4, 0.006, ny=11)
    y = m.positions[:, 1]
    clamp = np.nonzero(y <= y.min() + 1.5 * m.h)[0]
    scene = Scene(pinned=clamp)
    out = {}
    for integ, sub in (("semi_implicit", 200), ("xpbd", 20), ("xpbd", 80)):
        sim = Simulator(m, MAT, NumericalParams(air_damping=40.0), scene, integrator=integ, bending="lines",
                        dt=2e-3, substeps=sub)
        assert sim.run_until_settled(v_tol=1e-6, hold_steps=50, max_time=4.0)
        out[(integ, sub)] = sim.positions()[:, 2].min()
    ref = out[("semi_implicit", 200)]
    e20 = abs(out[("xpbd", 20)] - ref)
    e80 = abs(out[("xpbd", 80)] - ref)
    assert e80 < e20 or e80 < 1e-3 * abs(ref)
    assert e80 < 0.02 * abs(ref)
