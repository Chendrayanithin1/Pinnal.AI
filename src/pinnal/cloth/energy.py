"""Energy diagnostics, in NumPy (host side, called every N steps).

Total energy E = KE + gravitational PE + elastic PE (springs + hinges). The skip-one
springs and the hinges are alternative bending models; `bending` selects which one
counts, matching what the solver uses.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .material import SolverConstants, tension_eval
from .mesh import DIAGONAL, ClothMesh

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


def struct_energy(x: np.ndarray, mesh: ClothMesh, c: SolverConstants) -> float:
    """Structural springs: linear law, or E = w*L0*Psi(eps) for curve springs."""
    curve = c.struct_curve if c.struct_curve is not None else -np.ones(len(mesh.struct), np.int64)
    lin = curve < 0
    E = spring_energy(x, mesh.struct[lin], c.struct_k[lin], c.struct_rest[lin])
    for ci, knots in enumerate(c.curves or []):
        sel = curve == ci
        if not sel.any():
            continue
        pairs, L0 = mesh.struct[sel], c.struct_rest[sel]
        eps = np.linalg.norm(x[pairs[:, 1]] - x[pairs[:, 0]], axis=1) / L0 - 1.0
        _, _, psi = tension_eval(knots, eps)
        E += float(np.sum(mesh.struct_width[sel] * L0 * psi))
    return E


def shear_energy(x: np.ndarray, mesh: ClothMesh, c: SolverConstants) -> float:
    """Angle-based shear: sum over cell corners of k_c s^2 / 2, s = e_u_hat . e_v_hat."""
    u, o, v = (mesh.shear_corners[:, k] for k in range(3))
    eu = x[u] - x[o]
    ev = x[v] - x[o]
    s = np.einsum("ij,ij->i", eu, ev) / (np.linalg.norm(eu, axis=1) * np.linalg.norm(ev, axis=1))
    return float(np.sum(0.5 * c.shear_corner_k * s * s))


def coupling_energy(x: np.ndarray, mesh: ClothMesh, c: SolverConstants) -> float:
    """Poisson coupling: sum over cell corners of k eps_c eps_w (see material.py)."""
    if c.couple_k is None or not np.any(c.couple_k):
        return 0.0
    u, o, v = (mesh.shear_corners[:, k] for k in range(3))
    ec = np.linalg.norm(x[u] - x[o], axis=1) / c.couple_rest[:, 0] - 1.0
    ew = np.linalg.norm(x[v] - x[o], axis=1) / c.couple_rest[:, 1] - 1.0
    return float(np.sum(c.couple_k * ec * ew))


def line_energy(x: np.ndarray, a: np.ndarray, b: np.ndarray, c: np.ndarray, k: np.ndarray) -> float:
    """Grid-line bending: sum k (1 - e1_hat . e2_hat), e1 = x_b - x_a, e2 = x_c - x_b."""
    if len(a) == 0:
        return 0.0
    e1 = x[b] - x[a]
    e2 = x[c] - x[b]
    cos = np.einsum("ij,ij->i", e1, e2) / (np.linalg.norm(e1, axis=1) * np.linalg.norm(e2, axis=1))
    return float(np.sum(k * (1.0 - cos)))


def hinge_energy(x, hinges, k, rest) -> float:
    if len(hinges) == 0:
        return 0.0
    th = dihedral_angles(x, hinges)
    return float(0.5 * np.sum(k * (th - rest) ** 2))


@dataclass
class EnergyBreakdown:
    kinetic: float
    gravity: float
    stretch: float  # structural + shear springs + Poisson coupling
    bending: float

    @property
    def total(self) -> float:
        return self.kinetic + self.gravity + self.stretch + self.bending


def energy(x: np.ndarray, v: np.ndarray, mesh: ClothMesh, c: SolverConstants, bending: str) -> EnergyBreakdown:
    ke = 0.5 * float(np.sum(c.mass * np.einsum("ij,ij->i", v, v)))
    pe = float(np.sum(c.mass * GRAVITY * x[:, 2]))
    st = struct_energy(x, mesh, c) + shear_energy(x, mesh, c) + coupling_energy(x, mesh, c)
    if bending == "dihedral":
        be = hinge_energy(x, mesh.hinges, c.hinge_k, c.hinge_rest)
    elif bending == "lines":
        diag = mesh.hinge_dir == DIAGONAL  # twist only
        be = (line_energy(x, mesh.bend[:, 0], mesh.bend_mid, mesh.bend[:, 1], c.line_k)
              + hinge_energy(x, mesh.hinges[diag], c.hinge_k[diag], c.hinge_rest[diag]))
    elif bending == "springs":
        be = spring_energy(x, mesh.bend, c.bend_k, c.bend_rest)
    else:
        raise ValueError(bending)
    return EnergyBreakdown(ke, pe, st, be)
