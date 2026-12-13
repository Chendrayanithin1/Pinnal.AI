"""Standard scenes used by the acceptance checks (and reused by Phase 2)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .mesh import ClothMesh, make_grid
from .sim import Disc, Scene

# Cusick drape geometry (BS EN ISO 9073-9): 300 mm specimen, clamped between 180 mm discs
CUSICK_SPECIMEN_RADIUS = 0.15
CUSICK_DISC_RADIUS = 0.09


@dataclass
class SceneSetup:
    mesh: ClothMesh
    scene: Scene
    x0: np.ndarray


def hanging_sheet(n: int, size: float = 0.3) -> SceneSetup:
    """Square sheet, horizontal at z = 0, pinned at the two corners of one edge (y max)."""
    mesh = make_grid(n, size)
    pins = np.array([mesh.find_vertex(0, n - 1), mesh.find_vertex(n - 1, n - 1)])
    return SceneSetup(mesh, Scene(pinned=pins), mesh.positions.copy())


def cusick_preview(n: int, thickness: float) -> SceneSetup:
    """Circular 300 mm specimen on a 180 mm disc; the clamped centre (r <= 90 mm) is pinned.

    `n` is the number of grid nodes across the 300 mm square the specimen is cut from.
    The specimen starts flat, resting one collision thickness above the disc.
    """
    R = CUSICK_SPECIMEN_RADIUS
    mesh = make_grid(n, 2 * R, center=(0.0, 0.0, thickness), disc_radius=R)
    r = np.hypot(mesh.positions[:, 0], mesh.positions[:, 1])
    pins = np.nonzero(r <= CUSICK_DISC_RADIUS - 1e-9)[0]
    scene = Scene(disc=Disc((0.0, 0.0, 0.0), CUSICK_DISC_RADIUS), pinned=pins)
    return SceneSetup(mesh, scene, mesh.positions.copy())
