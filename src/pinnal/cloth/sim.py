"""Simulator: owns the Warp state and advances it with either integrator.

    sim = Simulator(mesh, material, NumericalParams(), Scene(...),
                    integrator="xpbd", bending="dihedral", dt=1e-3, substeps=10)
    sim.run_until_settled()
    x = sim.positions()

`dt` is the frame step. For XPBD each frame is split into `substeps`; for semi-implicit
Euler `substeps` also splits the frame (the actual step is dt/substeps).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import warp as wp

from .. import device as dev
from . import collision as col
from . import forces
from .energy import GRAVITY, EnergyBreakdown, energy
from .integrators import semi_implicit, xpbd
from .material import Material, NumericalParams, SolverConstants, build_constants
from .mesh import DIAGONAL, ClothMesh

R = wp.float64
V3 = wp.vec3d


@dataclass
class Sphere:
    center: tuple[float, float, float]
    radius: float


@dataclass
class Disc:
    center_top: tuple[float, float, float]  # centre of the top face
    radius: float
    thickness: float = 0.01  # m, solid disc depth


@dataclass
class Scene:
    sphere: Sphere | None = None
    disc: Disc | None = None
    pinned: np.ndarray = field(default_factory=lambda: np.zeros(0, np.int64))
    gravity: float = GRAVITY


def dashpot(k: np.ndarray, pairs: np.ndarray, mass: np.ndarray, ratio: float) -> np.ndarray:
    """Per-spring dashpot c = 2*zeta*sqrt(k*mu), mu = reduced mass of the two ends."""
    if len(pairs) == 0:
        return np.zeros(0)
    ma, mb = mass[pairs[:, 0]], mass[pairs[:, 1]]
    mu = ma * mb / (ma + mb)
    return 2.0 * ratio * np.sqrt(k * mu)


class Simulator:
    def __init__(
        self,
        mesh: ClothMesh,
        material: Material,
        numerical: NumericalParams,
        scene: Scene,
        integrator: str = "xpbd",
        bending: str = "lines",
        dt: float = 1e-3,
        substeps: int = 10,
        x0: np.ndarray | None = None,
        device: str | None = None,
    ):
        """bending: "lines" (grid-line bending + diagonal twist hinges, default since
        2026-12-13), "dihedral" (all edge hinges; ~30% too soft, kept for comparison) or
        "springs" (skip-one springs)."""
        if integrator not in ("xpbd", "semi_implicit"):
            raise ValueError(integrator)
        if bending not in ("lines", "dihedral", "springs"):
            raise ValueError(bending)
        self.mesh, self.material, self.num, self.scene = mesh, material, numerical, scene
        self.integrator, self.bending = integrator, bending
        self.dt, self.substeps = float(dt), int(substeps)
        self.device = device or dev.get_device()
        self.const: SolverConstants = build_constants(mesh, material, numerical)
        self.time = 0.0
        self.steps = 0

        c = self.const
        inv_mass = 1.0 / c.mass
        inv_mass[np.asarray(scene.pinned, np.int64)] = 0.0
        self.inv_mass_np = inv_mass

        # axial springs: structural, plus skip-one springs if that bending model is used.
        # Shear is angle-based (cell corners), handled separately below.
        pairs = [mesh.struct]
        ks = [c.struct_k]
        kmax = [c.struct_k_max]
        rests = [c.struct_rest]
        curve = [c.struct_curve]
        width = [mesh.struct_width]
        if bending == "springs":
            pairs.append(mesh.bend)
            ks.append(c.bend_k)
            kmax.append(c.bend_k)
            rests.append(c.bend_rest)
            curve.append(-np.ones(len(mesh.bend), np.int64))
            width.append(np.zeros(len(mesh.bend)))
        pairs = np.concatenate(pairs)
        ks = np.concatenate(ks)
        kmax = np.concatenate(kmax)
        rests = np.concatenate(rests)
        curve = np.concatenate(curve)
        width = np.concatenate(width)
        damp = dashpot(ks, pairs, c.mass, numerical.spring_damping_ratio)
        # knot table for nonlinear tension curves (a dummy entry keeps the arrays non-empty)
        starts, counts, keps, kT = [], [], [], []
        for knots in c.curves or []:
            starts.append(len(keps))
            counts.append(len(knots))
            keps += [k[0] for k in knots]
            kT += [k[1] for k in knots]
        if not keps:
            starts, counts, keps, kT = [0], [1], [1.0], [1.0]
        if bending == "dihedral":
            hsel = np.ones(len(mesh.hinges), bool)
        elif bending == "lines":
            hsel = mesh.hinge_dir == DIAGONAL  # twist only; bending comes from the grid lines
        else:
            hsel = np.zeros(len(mesh.hinges), bool)
        hinges, hk, hr = mesh.hinges[hsel], c.hinge_k[hsel], c.hinge_rest[hsel]
        if bending == "lines":
            triples = np.stack([mesh.bend[:, 0], mesh.bend_mid, mesh.bend[:, 1]], 1)
            lk = c.line_k
        else:
            triples, lk = np.zeros((0, 3), np.int64), np.zeros(0)
        corners, ck = mesh.shear_corners, c.shear_corner_k
        cpk, cpr = c.couple_k, c.couple_rest
        if integrator == "xpbd" and np.any(cpk):
            # lam eps_c eps_w is indefinite on its own, so it isn't a valid XPBD constraint; it
            # would need a combined per-corner membrane constraint. Fail loudly, never silently.
            raise NotImplementedError("Poisson coupling (poisson_wale > 0) is implemented for semi_implicit only")

        if integrator == "xpbd":
            corder, self.shear_colors = xpbd.color_order(xpbd.greedy_color(corners))
            corners, ck = corners[corder], ck[corder]
            order, self.spring_colors = xpbd.color_order(xpbd.greedy_color(pairs))
            pairs, ks, kmax, rests, damp = pairs[order], ks[order], kmax[order], rests[order], damp[order]
            curve, width = curve[order], width[order]
            horder, self.hinge_colors = xpbd.color_order(xpbd.greedy_color(hinges))
            hinges, hk, hr = hinges[horder], hk[horder], hr[horder]
            lorder, self.line_colors = xpbd.color_order(xpbd.greedy_color(triples))
            triples, lk = triples[lorder], lk[lorder]

        d = self.device
        x_init = mesh.positions if x0 is None else x0
        self.x = wp.array(x_init.astype(np.float64), dtype=V3, device=d)
        self.v = wp.zeros(mesh.n_vertices, dtype=V3, device=d)
        self.x_prev = wp.zeros_like(self.x)
        self.f = wp.zeros_like(self.x)
        self.inv_mass = wp.array(inv_mass, dtype=R, device=d)
        self.pairs = wp.array(pairs.astype(np.int32), dtype=wp.vec2i, device=d)
        self.k = wp.array(ks, dtype=R, device=d)
        self.rest = wp.array(rests, dtype=R, device=d)
        self.damp = wp.array(damp, dtype=R, device=d)
        self.k_max_np = kmax
        self.curve = wp.array(curve.astype(np.int32), dtype=int, device=d)
        self.width = wp.array(width, dtype=R, device=d)
        self.curve_start = wp.array(np.array(starts, np.int32), dtype=int, device=d)
        self.curve_count = wp.array(np.array(counts, np.int32), dtype=int, device=d)
        self.keps = wp.array(np.array(keps, float), dtype=R, device=d)
        self.kT = wp.array(np.array(kT, float), dtype=R, device=d)
        self.corners = wp.array(corners.astype(np.int32), dtype=wp.vec3i, device=d)
        self.ck = wp.array(ck, dtype=R, device=d)
        self.n_corners = len(corners)
        # Poisson coupling shares the corner list (semi-implicit only, so never colour-reordered)
        self.cpk = wp.array(cpk, dtype=R, device=d)
        self.cpr = wp.array(cpr, dtype=wp.vec2d, device=d)
        self.n_couple = len(cpk) if np.any(cpk) else 0
        self.step_callback = None  # optional f(sim) after every substep (e.g. a test-harness lock)
        self.hinges = wp.array(hinges.astype(np.int32), dtype=wp.vec4i, device=d)
        self.hk = wp.array(hk, dtype=R, device=d)
        self.hr = wp.array(hr, dtype=R, device=d)
        self.n_springs = len(pairs)
        self.n_hinges = len(hinges)
        self.triples = wp.array(triples.astype(np.int32), dtype=wp.vec3i, device=d)
        self.lk = wp.array(lk, dtype=R, device=d)
        self.n_lines = len(triples)
        self.gravity = V3(R(0.0), R(0.0), R(-scene.gravity))

        # self-collision
        self.self_radius = numerical.self_collision_radius or max(numerical.thickness, 0.5 * mesh.h)
        if numerical.self_collision:
            self.grid = wp.HashGrid(64, 64, 64, device=d)
            self.x32 = wp.zeros(mesh.n_vertices, dtype=wp.vec3, device=d)
            self.grid_ij = wp.array(mesh.grid_ij.astype(np.int32), dtype=wp.vec2i, device=d)
            self.dx = wp.zeros_like(self.x)
            self.dv = wp.zeros_like(self.x)

    # ------------------------------------------------------------------ stepping
    def step(self) -> None:
        hs = self.dt / self.substeps
        for _ in range(self.substeps):
            if self.integrator == "xpbd":
                self._xpbd_substep(hs)
            else:
                self._semi_implicit_step(hs)
            if self.step_callback is not None:
                self.step_callback(self)
        self.time += self.dt
        self.steps += 1

    def run(self, n_steps: int, callback=None, every: int = 1) -> None:
        for s in range(n_steps):
            self.step()
            if callback is not None and (s + 1) % every == 0:
                callback(self)

    def run_until_settled(
        self, v_tol: float = 1e-4, hold_steps: int = 200, max_time: float = 10.0, check_every: int = 10
    ) -> bool:
        """Step until max |v| < v_tol for `hold_steps` consecutive frames. Returns True if settled."""
        calm = 0
        while self.time < max_time:
            self.step()
            if self.steps % check_every == 0:
                vmax = float(np.max(np.linalg.norm(self.v.numpy(), axis=1)))
                if not np.isfinite(vmax):
                    return False
                calm = calm + check_every if vmax < v_tol else 0
                if calm >= hold_steps:
                    return True
        return False

    def _accumulate_forces(self, f, v) -> None:
        d = self.device
        f.zero_()
        if self.n_springs:
            wp.launch(forces.spring_forces, self.n_springs,
                      [self.x, v, self.pairs, self.k, self.rest, self.damp, self.curve, self.width,
                       self.curve_start, self.curve_count, self.keps, self.kT, f], device=d)
        if self.n_hinges:
            wp.launch(forces.hinge_forces, self.n_hinges, [self.x, self.hinges, self.hk, self.hr, f], device=d)
        if self.n_lines:
            wp.launch(forces.line_bend_forces, self.n_lines, [self.x, self.triples, self.lk, f], device=d)
        if self.n_corners:
            wp.launch(forces.shear_forces, self.n_corners, [self.x, self.corners, self.ck, f], device=d)
        if self.n_couple:
            wp.launch(forces.coupling_forces, self.n_couple, [self.x, self.corners, self.cpk, self.cpr, f], device=d)

    def _semi_implicit_step(self, dt: float) -> None:
        d, n = self.device, self.mesh.n_vertices
        self._accumulate_forces(self.f, self.v)
        wp.launch(semi_implicit.integrate, n,
                  [self.x, self.v, self.f, self.inv_mass, self.gravity, R(self.num.air_damping), R(dt)], device=d)
        self._contacts(dt, velocity_form=True)

    def _xpbd_substep(self, hs: float) -> None:
        d, n = self.device, self.mesh.n_vertices
        wp.launch(xpbd.predict, n,
                  [self.x, self.v, self.x_prev, self.inv_mass, self.gravity, R(self.num.air_damping), R(hs)], device=d)
        for off, cnt in self.spring_colors:
            wp.launch(xpbd.solve_springs, cnt,
                      [self.x, self.x_prev, self.inv_mass, self.pairs, self.k, self.rest, self.damp,
                       self.curve, self.width, self.curve_start, self.curve_count, self.keps, self.kT,
                       off, R(hs)],
                      device=d)
        for off, cnt in self.shear_colors:
            wp.launch(xpbd.solve_shear, cnt, [self.x, self.inv_mass, self.corners, self.ck, off, R(hs)], device=d)
        for off, cnt in self.hinge_colors:
            wp.launch(xpbd.solve_hinges, cnt,
                      [self.x, self.inv_mass, self.hinges, self.hk, self.hr, off, R(hs)], device=d)
        for off, cnt in self.line_colors:
            wp.launch(xpbd.solve_lines, cnt, [self.x, self.inv_mass, self.triples, self.lk, off, R(hs)], device=d)
        self._contacts(hs, velocity_form=False)
        wp.launch(xpbd.update_velocity, n, [self.x, self.x_prev, self.v, R(hs)], device=d)

    def _contacts(self, dt: float, velocity_form: bool) -> None:
        d, n, num, sc = self.device, self.mesh.n_vertices, self.num, self.scene
        off, mu = R(num.thickness), R(num.friction)
        second = self.v if velocity_form else self.x_prev
        if sc.sphere is not None:
            k = col.sphere_velocity if velocity_form else col.sphere_position
            wp.launch(k, n, [self.x, second, self.inv_mass, V3(*sc.sphere.center), R(sc.sphere.radius), off, mu],
                      device=d)
        if sc.disc is not None:
            k = col.disc_velocity if velocity_form else col.disc_position
            wp.launch(k, n, [self.x, second, self.inv_mass, V3(*sc.disc.center_top), R(sc.disc.radius),
                             R(sc.disc.thickness), off, mu], device=d)
        if num.self_collision:
            wp.launch(col.to_float32, n, [self.x, self.x32], device=d)
            self.grid.build(self.x32, float(self.self_radius))
            wp.launch(col.self_collide, n,
                      [self.grid.id, self.x32, self.x, self.v, self.inv_mass, self.grid_ij,
                       R(self.self_radius), 2, self.dx, self.dv], device=d)
            wp.launch(col.apply_delta, n, [self.x, self.dx], device=d)
            if velocity_form:
                wp.launch(col.apply_delta, n, [self.v, self.dv], device=d)

    # ------------------------------------------------------------------ readout
    def positions(self) -> np.ndarray:
        return self.x.numpy().copy()

    def velocities(self) -> np.ndarray:
        return self.v.numpy().copy()

    def energy(self) -> EnergyBreakdown:
        return energy(self.positions(), self.velocities(), self.mesh, self.const, self.bending)

    def set_positions(self, idx: np.ndarray, x: np.ndarray) -> None:
        """Move nodes kinematically (e.g. a test clamp) and zero their velocity.

        Intended for pinned nodes (inverse mass 0), which the integrators never move, so
        the clamp stays exactly where it is put."""
        xa, va = self.x.numpy(), self.v.numpy()
        xa[idx] = x
        va[idx] = 0.0
        self.x.assign(xa)
        self.v.assign(va)

    def internal_forces(self, include_damping: bool = False) -> np.ndarray:
        """Elastic (and optionally dashpot) forces on every node at the current state, without
        stepping. The negative of the sum over a clamp's nodes is the force the clamp applies."""
        f = wp.zeros_like(self.x)
        v = self.v if include_damping else wp.zeros_like(self.v)
        self._accumulate_forces(f, v)
        return f.numpy()

    def stable_dt_estimate(self) -> float:
        """2/omega_max with the Gershgorin bound omega_max^2 <= 2 max_i(sum_j k_ij)/m_i.

        Axial springs plus shear corners; bending is far softer for fabrics (B/h^2 << K) and
        is ignored. Ignores damping, which lowers the true limit slightly. Nonlinear
        tension springs use the largest tangent stiffness on their curve, so the bound holds
        at every strain. A shear corner's linearised stiffness is about k_c/h^2 = G/4; it is
        counted as 2 k_c/h^2 on each of its three nodes, to stay conservative.
        """
        n = self.mesh.n_vertices
        ksum = np.zeros(n)
        p = self.pairs.numpy()
        k = self.k_max_np
        np.add.at(ksum, p[:, 0], k)
        np.add.at(ksum, p[:, 1], k)
        cn = self.corners.numpy()
        kc = 2.0 * self.ck.numpy() / self.mesh.h**2
        if self.n_couple:  # coupling corner: |Hessian| ~ lam/4 = k/h^2, counted the same way
            kc = kc + 2.0 * np.abs(self.cpk.numpy()) / self.mesh.h**2
        for j in range(3):
            np.add.at(ksum, cn[:, j], kc)
        free = self.inv_mass_np > 0
        w2 = 2.0 * np.max(ksum[free] * self.inv_mass_np[free])
        return 2.0 / np.sqrt(w2)
