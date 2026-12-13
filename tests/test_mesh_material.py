"""Mesh topology and the continuum -> solver mapping (resolution independence)."""

from pathlib import Path

import numpy as np
import pytest

from pinnal.cloth.energy import dihedral_angles, hinge_energy, spring_energy
from pinnal.cloth.material import Material, NumericalParams, build_constants, load_param_table, material_from_table
from pinnal.cloth.mesh import COURSE, DIAGONAL, WALE, make_grid

ROOT = Path(__file__).resolve().parents[1]
MAT = Material(0.18, 400.0, 150.0, 20.0, 4e-6, 2e-6)
NUM = NumericalParams()


def test_full_grid_counts():
    n = 5
    m = make_grid(n, 0.4)
    cells = (n - 1) ** 2
    assert m.n_vertices == n * n
    assert len(m.triangles) == 2 * cells
    assert len(m.struct) == 2 * n * (n - 1)
    assert len(m.shear) == 2 * cells
    assert len(m.bend) == 2 * n * (n - 2)
    # interior edges = all edges - boundary edges; all edges = struct + one diagonal per cell
    assert len(m.hinges) == len(m.struct) + cells - 4 * (n - 1)
    assert m.total_area == pytest.approx(0.4**2)


def test_direction_tags():
    m = make_grid(4, 0.3)
    p = m.positions
    for (a, b), d in zip(m.struct, m.struct_dir):
        dx = p[b] - p[a]
        assert (d == COURSE) == (abs(dx[0]) > 0 and dx[1] == 0)
        assert (d == WALE) == (abs(dx[1]) > 0 and dx[0] == 0)
    # hinge on an edge along x resists curvature along y (wale)
    for hg, d in zip(m.hinges, m.hinge_dir):
        e = p[hg[1]] - p[hg[0]]
        if e[1] == 0:
            assert d == WALE
        elif e[0] == 0:
            assert d == COURSE
        else:
            assert d == DIAGONAL


def test_triangles_ccw_and_flat_hinges_zero():
    m = make_grid(6, 0.3)
    p = m.positions
    a, b, c = (p[m.triangles[:, k]] for k in range(3))
    assert np.all(np.cross(b - a, c - a)[:, 2] > 0)
    assert np.allclose(dihedral_angles(p, m.hinges), 0.0)


def test_disc_mask_area_converges():
    R = 0.15
    areas = [make_grid(n, 0.3, disc_radius=R).total_area for n in (31, 61, 121)]
    errs = [abs(a - np.pi * R**2) / (np.pi * R**2) for a in areas]
    assert errs[0] > errs[1] > errs[2]
    assert errs[2] < 0.03


@pytest.mark.parametrize("n", [11, 21, 41])
def test_mass_and_tensile_stiffness_resolution_independent(n):
    L = 0.3
    m = make_grid(n, L)
    c = build_constants(m, MAT, NUM)
    assert c.mass.sum() == pytest.approx(MAT.areal_density * L * L)
    # uniform strain eps along x, no lateral contraction: energy/area = 0.5*K_course*eps^2
    eps = 1e-3
    x = m.positions.copy()
    x[:, 0] *= 1 + eps
    E = spring_energy(x, m.struct, c.struct_k, c.struct_rest) + spring_energy(x, m.shear, c.shear_k, c.shear_rest)
    assert E / (L * L) == pytest.approx(0.5 * MAT.tensile_course * eps**2, rel=1e-3)


@pytest.mark.parametrize("n", [11, 21, 41])
def test_shear_stiffness(n):
    L = 0.3
    m = make_grid(n, L)
    c = build_constants(m, MAT, NUM)
    gam = 1e-3
    x = m.positions.copy()
    x[:, 0] += gam * x[:, 1]  # simple shear
    E = spring_energy(x, m.struct, c.struct_k, c.struct_rest) + spring_energy(x, m.shear, c.shear_k, c.shear_rest)
    assert E / (L * L) == pytest.approx(0.5 * MAT.shear * gam**2, rel=1e-2)


@pytest.mark.parametrize("n", [11, 21, 41])
@pytest.mark.parametrize("axis", ["wale", "course"])
def test_dihedral_cylinder_energy_matches_plate(n, axis):
    """Roll the sheet into a cylinder of curvature kappa: hinge energy = 0.5*B*kappa^2*area."""
    L, kappa = 0.2, 5.0
    m = make_grid(n, L)
    c = build_constants(m, MAT, NUM)
    x = m.positions.copy()
    R = 1 / kappa
    if axis == "wale":  # curvature along y
        phi = x[:, 1] / R
        x[:, 1], x[:, 2] = R * np.sin(phi), R * (1 - np.cos(phi))
        B = MAT.bending_wale
    else:
        phi = x[:, 0] / R
        x[:, 0], x[:, 2] = R * np.sin(phi), R * (1 - np.cos(phi))
        B = MAT.bending_course
    E = hinge_energy(x, m.hinges, c.hinge_k, c.hinge_rest)
    # interior edges see kappa*h; the continuum reference uses the area those edges cover
    expected = 0.5 * B * kappa**2 * L * (L - m.h)
    assert E == pytest.approx(expected, rel=2e-3)


def test_param_table_requires_source_and_status(tmp_path):
    t = load_param_table(ROOT / "params" / "phase1_placeholder.csv")
    mat = material_from_table(t)
    assert mat.areal_density == pytest.approx(0.18)
    assert all(r.status in {"assumed", "derived"} for r in t.rows.values())
    bad = tmp_path / "bad.csv"
    bad.write_text("name,value,unit,source,status\nshear,20,N/m,,assumed\n")
    with pytest.raises(ValueError):
        load_param_table(bad)


def test_material_rejects_k_below_g():
    with pytest.raises(ValueError):
        Material(0.18, 10.0, 10.0, 20.0, 1e-6, 1e-6)
