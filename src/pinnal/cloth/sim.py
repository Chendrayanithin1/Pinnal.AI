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
from .mesh import ClothMesh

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
        bending: str = "dihedral",
        dt: float = 1e-3,
        substeps: int = 10,
        x0: np.ndarray | None = None,
        device: str | None = None,
    ):
        if integrator not in ("xpbd", "semi_implicit"):
            raise ValueError(integrator)
        if bending not in ("dihedral", "springs"):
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

        # elastic springs: structural + shear, plus skip-one springs if that bending model is used
        pairs = [mesh.struct, mesh.shear]
        ks = [c.struct_k, c.shear_k]
        rests = [c.struct_rest, c.shear_rest]
        if bending == "springs":
            pairs.append(mesh.bend)
            ks.append(c.bend_k)
            rests.append(c.bend_rest)
        pairs = np.concatenate(pairs)
        ks = np.concatenate(ks)
        rests = np.concatenate(rests)
        damp = dashpot(ks, pairs, c.mass, numerical.spring_damping_ratio)
        hinges = mesh.hinges if bending == "dihedral" else np.zeros((0, 4), np.int64)
        hk = c.hinge_k if bending == "dihedral" else np.zeros(0)
        hr = c.hinge_rest if bending == "dihedral" else np.zeros(0)

        if integrator == "xpbd":
            order, self.spring_colors = xpbd.color_order(xpbd.greedy_color(pairs))
            pairs, ks, rests, damp = pairs[order], ks[order], rests[order], damp[order]
            horder, self.hinge_colors = xpbd.color_order(xpbd.greedy_color(hinges))
            hinges, hk, hr = hinges[horder], hk[horder], hr[horder]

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
        self.hinges = wp.array(hinges.astype(np.int32), dtype=wp.vec4i, device=d)
        self.hk = wp.array(hk, dtype=R, device=d)
        self.hr = wp.array(hr, dtype=R, device=d)
        self.n_springs = len(pairs)
        self.n_hinges = len(hinges)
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

    def _semi_implicit_step(self, dt: float) -> None:
        d, n = self.device, self.mesh.n_vertices
        self.f.zero_()
        if self.n_springs:
            wp.launch(forces.spring_forces, self.n_springs,
                      [self.x, self.v, self.pairs, self.k, self.rest, self.damp, self.f], device=d)
        if self.n_hinges:
            wp.launch(forces.hinge_forces, self.n_hinges, [self.x, self.hinges, self.hk, self.hr, self.f], device=d)
        wp.launch(semi_implicit.integrate, n,
                  [self.x, self.v, self.f, self.inv_mass, self.gravity, R(self.num.air_damping), R(dt)], device=d)
        self._contacts(dt, velocity_form=True)

    def _xpbd_substep(self, hs: float) -> None:
        d, n = self.device, self.mesh.n_vertices
        wp.launch(xpbd.predict, n,
                  [self.x, self.v, self.x_prev, self.inv_mass, self.gravity, R(self.num.air_damping), R(hs)], device=d)
        for off, cnt in self.spring_colors:
            wp.launch(xpbd.solve_springs, cnt,
                      [self.x, self.x_prev, self.inv_mass, self.pairs, self.k, self.rest, self.damp, off, R(hs)],
                      device=d)
        for off, cnt in self.hinge_colors:
            wp.launch(xpbd.solve_hinges, cnt,
                      [self.x, self.inv_mass, self.hinges, self.hk, self.hr, off, R(hs)], device=d)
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

    def stable_dt_estimate(self) -> float:
        """2/omega_max with the Gershgorin bound omega_max^2 <= 2 max_i(sum_j k_ij)/m_i.

        Springs only (axial stiffness); hinge stiffness is far smaller for fabrics. Ignores
        damping, which lowers the true limit slightly.
        """
        n = self.mesh.n_vertices
        ksum = np.zeros(n)
        p = self.pairs.numpy()
        k = self.k.numpy()
        np.add.at(ksum, p[:, 0], k)
        np.add.at(ksum, p[:, 1], k)
        free = self.inv_mass_np > 0
        w2 = 2.0 * np.max(ksum[free] * self.inv_mass_np[free])
        return 2.0 / np.sqrt(w2)
