"""Forces, both integrators, contacts and XPBD behaviour (fast unit tests)."""

import numpy as np
import pytest
import warp as wp

from pinnal import device as dev
from pinnal.cloth import forces
from pinnal.cloth.energy import dihedral_angles, hinge_energy, shear_energy, spring_energy
from pinnal.cloth.integrators.xpbd import color_order, greedy_color
from pinnal.cloth.material import Material, NumericalParams, build_constants
from pinnal.cloth.mesh import make_grid
from pinnal.cloth.sim import Disc, Scene, Simulator, Sphere

MAT = Material(0.18, 400.0, 150.0, 20.0, 4e-6, 2e-6)
D = dev.get_device()
V3 = wp.vec3d


def _kernel_forces(x, pairs, k, rest, hinges, hk, hr):
    n = len(x)
    xw = wp.array(x, dtype=V3, device=D)
    vw = wp.zeros(n, dtype=V3, device=D)
    f = wp.zeros(n, dtype=V3, device=D)
    if len(pairs):
        m = len(pairs)
        wp.launch(forces.spring_forces, m, [
            xw, vw, wp.array(pairs.astype(np.int32), dtype=wp.vec2i, device=D),
            wp.array(k, dtype=wp.float64, device=D), wp.array(rest, dtype=wp.float64, device=D),
            wp.zeros(m, dtype=wp.float64, device=D),
            wp.array(-np.ones(m, np.int32), dtype=int, device=D),  # all linear
            wp.zeros(m, dtype=wp.float64, device=D),
            wp.array([0], dtype=int, device=D), wp.array([1], dtype=int, device=D),
            wp.array([1.0], dtype=wp.float64, device=D), wp.array([1.0], dtype=wp.float64, device=D),
            f], device=D)
    if len(hinges):
        wp.launch(forces.hinge_forces, len(hinges), [
            xw, wp.array(hinges.astype(np.int32), dtype=wp.vec4i, device=D),
            wp.array(hk, dtype=wp.float64, device=D), wp.array(hr, dtype=wp.float64, device=D), f], device=D)
    return f.numpy()


def _perturbed(mesh, scale, seed=0):
    rng = np.random.default_rng(seed)
    return mesh.positions + rng.normal(0, scale, mesh.positions.shape)


@pytest.mark.parametrize("kind", ["springs", "hinges", "shear"])
def test_forces_are_minus_energy_gradient(kind):
    m = make_grid(5, 0.04)
    c = build_constants(m, MAT, NumericalParams())
    x = _perturbed(m, 0.3 * m.h)
    if kind == "springs":
        pairs = np.concatenate([m.struct, m.bend])
        k = np.concatenate([c.struct_k, c.bend_k])
        rest = np.concatenate([c.struct_rest, c.bend_rest])
        F = _kernel_forces(x, pairs, k, rest, np.zeros((0, 4)), [], [])
        E = lambda y: spring_energy(y, pairs, k, rest)
    elif kind == "shear":
        f = wp.zeros(len(x), dtype=V3, device=D)
        wp.launch(forces.shear_forces, len(m.shear_corners), [
            wp.array(x, dtype=V3, device=D), wp.array(m.shear_corners.astype(np.int32), dtype=wp.vec3i, device=D),
            wp.array(c.shear_corner_k, dtype=wp.float64, device=D), f], device=D)
        F = f.numpy()
        E = lambda y: shear_energy(y, m, c)
    else:
        F = _kernel_forces(x, np.zeros((0, 2)), [], [], m.hinges, c.hinge_k, c.hinge_rest)
        E = lambda y: hinge_energy(y, m.hinges, c.hinge_k, c.hinge_rest)
    eps = 1e-7 * m.h
    G = np.zeros_like(x)
    for i in range(len(x)):
        for a in range(3):
            xp, xm = x.copy(), x.copy()
            xp[i, a] += eps
            xm[i, a] -= eps
            G[i, a] = (E(xp) - E(xm)) / (2 * eps)
    assert np.abs(F + G).max() <= 1e-5 * np.abs(G).max()


def test_zero_force_at_rest():
    m = make_grid(6, 0.1)
    c = build_constants(m, MAT, NumericalParams())
    pairs = np.concatenate([m.struct, m.bend])
    k = np.concatenate([c.struct_k, c.bend_k])
    rest = np.concatenate([c.struct_rest, c.bend_rest])
    F = _kernel_forces(m.positions, pairs, k, rest, m.hinges, c.hinge_k, c.hinge_rest)
    assert np.abs(F).max() < 1e-12


@pytest.mark.parametrize("integrator", ["semi_implicit", "xpbd"])
def test_free_fall_matches_closed_form(integrator):
    m = make_grid(5, 0.1)
    num = NumericalParams(air_damping=0.0)
    dt, N = 1e-3, 200
    sim = Simulator(m, MAT, num, Scene(), integrator=integrator, dt=dt, substeps=1)
    sim.run(N)
    g = 9.81
    # symplectic Euler and XPBD both give z_N = z_0 - g dt^2 N(N+1)/2 for a rigid translation
    dz = sim.positions()[:, 2] - m.positions[:, 2]
    assert np.allclose(dz, -g * dt * dt * N * (N + 1) / 2, rtol=1e-9, atol=1e-12)
    assert np.allclose(sim.velocities()[:, 2], -g * dt * N, rtol=1e-9)


@pytest.mark.parametrize("integrator", ["semi_implicit", "xpbd"])
def test_pinned_points_do_not_move(integrator):
    m = make_grid(7, 0.1)
    pins = np.array([m.find_vertex(0, 6), m.find_vertex(6, 6)])
    sim = Simulator(m, MAT, NumericalParams(), Scene(pinned=pins), integrator=integrator,
                    dt=2e-4 if integrator == "semi_implicit" else 2e-3, substeps=1 if integrator == "semi_implicit" else 10)
    sim.run(100)
    assert np.array_equal(sim.positions()[pins], m.positions[pins])
    assert sim.positions()[:, 2].min() < -1e-3  # the rest of the cloth fell


def test_greedy_coloring_is_valid():
    m = make_grid(9, 0.1)
    for cons in (np.concatenate([m.struct, m.bend]), m.hinges, m.shear_corners,
                 np.stack([m.bend[:, 0], m.bend_mid, m.bend[:, 1]], 1)):
        colors = greedy_color(cons)
        order, groups = color_order(colors)
        for off, cnt in groups:
            verts = cons[order[off:off + cnt]].ravel()
            assert len(np.unique(verts)) == len(verts)


@pytest.mark.parametrize("integrator", ["semi_implicit", "xpbd"])
def test_sphere_no_penetration(integrator):
    m = make_grid(15, 0.3, center=(0, 0, 0.11))
    sph = Sphere((0.0, 0.0, 0.0), 0.1)
    num = NumericalParams()
    dt, sub = (5e-5, 1) if integrator == "semi_implicit" else (2e-3, 10)
    sim = Simulator(m, MAT, num, Scene(sphere=sph), integrator=integrator, dt=dt, substeps=sub)
    sim.run(int(0.3 / dt))
    r = np.linalg.norm(sim.positions() - np.array(sph.center), axis=1)
    assert r.min() >= sph.radius + num.thickness - 1e-4
    assert np.isfinite(sim.positions()).all()


def test_disc_rim_catches_cloth_and_overhang_hangs():
    """Cloth released flat on a disc rests on the top face; the overhang falls below it."""
    m = make_grid(21, 0.3, center=(0, 0, 0.0006))
    disc = Disc((0.0, 0.0, 0.0), 0.09)
    num = NumericalParams()
    sim = Simulator(m, MAT, num, Scene(disc=disc), integrator="xpbd", dt=2e-3, substeps=10)
    sim.run(250)
    x = sim.positions()
    r = np.hypot(x[:, 0], x[:, 1])
    on_top = r < 0.07
    assert np.all(x[on_top, 2] > -1e-4)  # nothing falls through the face
    assert x[r > 0.13, 2].max() < -0.02  # the overhang drapes down
    # nothing ends up inside the solid disc
    inside = (np.hypot(x[:, 0], x[:, 1]) < disc.radius - 1e-4) & (x[:, 2] < -1e-4) & (x[:, 2] > -disc.thickness)
    assert not inside.any()


@pytest.mark.parametrize("integrator", ["semi_implicit", "xpbd"])
def test_self_collision_separates_folded_layers(integrator):
    """Lay the top half of a strip over the bottom half, interpenetrating; contacts push them apart."""
    n = 9
    m = make_grid(n, 0.08)
    num = NumericalParams(self_collision=True, air_damping=5.0)
    x0 = m.positions.copy()
    gi = m.grid_ij
    top = gi[:, 1] >= n // 2 + 1
    mirror = (n - 1) - gi[top, 1]  # row j folds onto row n-1-j
    x0[top, 1] = m.positions[[m.find_vertex(i, j) for i, j in zip(gi[top, 0], mirror)], 1]
    rad = max(num.thickness, 0.5 * m.h)
    x0[top, 2] = 0.3 * rad
    scene = Scene()
    scene.gravity = 0.0
    dt, sub = (2e-5, 1) if integrator == "semi_implicit" else (1e-3, 10)
    sim = Simulator(m, MAT, num, scene, integrator=integrator, dt=dt, substeps=sub, x0=x0)
    sim.run(int(0.05 / dt))
    x = sim.positions()
    a, b = np.nonzero(top)[0], np.nonzero(~top & (gi[:, 1] < n // 2))[0]
    dist = np.linalg.norm(x[a][:, None, :] - x[b][None, :, :], axis=2)
    far = (np.abs(gi[a][:, None, 1] - gi[b][None, :, 1]) > 2) | (np.abs(gi[a][:, None, 0] - gi[b][None, :, 0]) > 2)
    assert dist[far].min() > 0.9 * rad


def test_xpbd_near_rigid_keeps_lengths():
    stiff = Material(0.18, 1e7, 1e7, 1e6, 4e-6, 2e-6)
    m = make_grid(11, 0.2)
    pins = np.array([m.find_vertex(0, 10), m.find_vertex(10, 10)])
    sim = Simulator(m, stiff, NumericalParams(), Scene(pinned=pins), integrator="xpbd", dt=2e-3, substeps=20)
    sim.run(250)
    x = sim.positions()
    L = np.linalg.norm(x[m.struct[:, 1]] - x[m.struct[:, 0]], axis=1)
    assert np.abs(L / sim.const.struct_rest - 1).max() < 5e-3


def test_xpbd_soft_stretch_matches_static_tension():
    """A hanging strip in XPBD sags by the static mass-spring answer (compliance is physical)."""
    m = make_grid(11, 0.1)
    top = np.array([m.find_vertex(i, 10) for i in range(11)])
    soft = Material(0.18, 2.0, 2.0, 0.5, 1e-7, 1e-7)
    sim = Simulator(m, soft, NumericalParams(air_damping=20.0), Scene(pinned=top),
                    integrator="xpbd", dt=2e-3, substeps=20)
    sim.run(1500)
    x = sim.positions()
    bottom = np.array([m.find_vertex(i, 0) for i in range(1, 10)])
    # hanging sheet, no lateral contraction: extension = rho*g*L^2/(2 K)
    expected = 0.18 * 9.81 * 0.1**2 / (2 * soft.tensile_wale)
    stretch = (x[top, 2].mean() - x[bottom, 2].mean()) - 0.1
    assert stretch == pytest.approx(expected, rel=0.25)


def test_hinge_angle_kernel_matches_numpy_on_fold():
    m = make_grid(5, 0.04)
    x = m.positions.copy()
    fold = x[:, 1] > 0
    x[fold, 2] = x[fold, 1] * np.tan(0.4)  # fold up by 0.4 rad about the x axis
    th = dihedral_angles(x, m.hinges)
    on_fold = np.isclose(np.abs(th), 0.4, atol=1e-9)
    assert on_fold.sum() == 4  # the 4 edges along the fold line y = 0
    assert np.allclose(th[~on_fold], 0.0, atol=1e-12)


def test_xpbd_is_deterministic():
    m = make_grid(15, 0.3, center=(0, 0, 0.11))
    def run():
        sim = Simulator(m, MAT, NumericalParams(), Scene(sphere=Sphere((0, 0, 0), 0.1)),
                        integrator="xpbd", dt=2e-3, substeps=10)
        sim.run(60)
        return sim.positions()
    assert np.array_equal(run(), run())
