"""Energy diagnostics, in NumPy (host side, called every N steps).

Total energy E = KE + gravitational PE + elastic PE (springs + hinges). The skip-one
springs and the hinges are alternative bending models; `bending` selects which one
counts, matching what the solver uses.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .material import SolverConstants
from .mesh import ClothMesh

GRAVITY = 9.81


def dihedral_angles(x: np.ndarray, hinges: np.ndarray) -> np.ndarray:
    """Signed bending angle per hinge (0 when flat). Same convention as the Warp kernels.

    theta = atan2((N2 x N1) . e_hat, N1 . N2), with N1 = (x2-x0) x (x2-x1) and
    N2 = (x3-x1) x (x3-x0). Its gradient is the closed form in forces.py.
    """
    x0, x1, x2, x3 = (x[hinges[:, k]] for k in range(4))
    n1 = np.cross(x2 - x0, x2 - x1)
    n2 = np.cross(x3 - x1, x3 - x0)
    e = x1 - x0
    e_hat = e / np.linalg.norm(e, axis=1, keepdims=True)
    s = np.einsum("ij,ij->i", np.cross(n2, n1), e_hat)
    c = np.einsum("ij,ij->i", n1, n2)
    return np.arctan2(s, c)


def spring_energy(x, pairs, k, rest) -> float:
    if len(pairs) == 0:
        return 0.0
    length = np.linalg.norm(x[pairs[:, 1]] - x[pairs[:, 0]], axis=1)
    return float(0.5 * np.sum(k * (length - rest) ** 2))


def hinge_energy(x, hinges, k, rest) -> float:
    if len(hinges) == 0:
        return 0.0
    th = dihedral_angles(x, hinges)
    return float(0.5 * np.sum(k * (th - rest) ** 2))


@dataclass
class EnergyBreakdown:
    kinetic: float
    gravity: float
    stretch: float  # structural + shear springs
    bending: float

    @property
    def total(self) -> float:
        return self.kinetic + self.gravity + self.stretch + self.bending


def energy(x: np.ndarray, v: np.ndarray, mesh: ClothMesh, c: SolverConstants, bending: str) -> EnergyBreakdown:
    ke = 0.5 * float(np.sum(c.mass * np.einsum("ij,ij->i", v, v)))
    pe = float(np.sum(c.mass * GRAVITY * x[:, 2]))
    st = spring_energy(x, mesh.struct, c.struct_k, c.struct_rest) + spring_energy(x, mesh.shear, c.shear_k, c.shear_rest)
    if bending == "dihedral":
        be = hinge_energy(x, mesh.hinges, c.hinge_k, c.hinge_rest)
    elif bending == "springs":
        be = spring_energy(x, mesh.bend, c.bend_k, c.bend_rest)
    else:
        raise ValueError(bending)
    return EnergyBreakdown(ke, pe, st, be)
