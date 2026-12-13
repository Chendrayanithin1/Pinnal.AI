"""Continuum fabric properties -> per-element solver constants.

The solver only ever sees continuum quantities (per unit width / per unit area), so the
same fabric gives the same physics at every grid resolution. Derivations for a square
grid with spacing h:

Structural springs (k = (K - G) * w / h, w = tributary width):
    An interior grid edge carries a strip of width h, so k = K for an interior spring,
    independent of h. The two diagonal shear springs in each cell also stiffen uniaxial
    tension by exactly G (for strain along x with no lateral contraction), so G is
    subtracted to keep the total tensile stiffness at K. This requires K > G.

Shear springs (k = G):
    Under pure shear gamma each diagonal stretches by gamma*h/sqrt(2). Two diagonals per
    cell store k*gamma^2*h^2/2, the continuum stores G*gamma^2*h^2/2, so k = G.

Dihedral hinges (k_e = B * |e|^2 / (A1 + A2), E_e = k_e * theta^2 / 2):
    Bend the sheet into a cylinder of curvature kappa about x. In this triangulation
    every triangle in a cell row shares one normal, so only the edges along x carry an
    angle, theta = kappa*h, and there is one such edge per h^2. The energy per area is
    B*kappa^2/2, which is the continuum plate energy, so the coefficient is exactly 1.
    Hinges along the diagonals only feel twist or oblique bending; they use
    B_diag = sqrt(B_wale * B_course) (open question in NOTES.md).

Skip-one bending springs (k = c * B * w / h^3, c = bend_spring_factor, assumed):
    A skip-one spring's length changes only at second order in the bend angle, so it has
    no linear bending stiffness and no consistent mapping to B exists. The scaling and c
    are a heuristic, kept so the brief's spring model can be compared with dihedral
    bending.

Mass: m_i = rho_A * (lumped vertex area).
"""

from __future__ import annotations

import csv
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .mesh import COURSE, DIAGONAL, WALE, ClothMesh


@dataclass(frozen=True)
class Material:
    areal_density: float  # kg/m^2 (GSM / 1000)
    tensile_wale: float  # N/m, small-strain tensile stiffness per unit width
    tensile_course: float  # N/m
    shear: float  # N/m, in-plane shear stiffness
    bending_wale: float  # N*m, bending rigidity for curvature along the wale
    bending_course: float  # N*m

    def __post_init__(self):
        for name in ("areal_density", "tensile_wale", "tensile_course", "shear", "bending_wale", "bending_course"):
            if not getattr(self, name) > 0:
                raise ValueError(f"{name} must be positive")
        if min(self.tensile_wale, self.tensile_course) <= self.shear:
            raise ValueError("tensile stiffness must exceed shear stiffness (see material.py)")


@dataclass(frozen=True)
class NumericalParams:
    """Settings that are not material properties. Values are assumed; see NOTES.md."""

    thickness: float = 0.6e-3  # m, collision offset
    friction: float = 0.3  # Coulomb coefficient for sphere / disc contact
    air_damping: float = 2.0  # 1/s, force = -c * m * v
    spring_damping_ratio: float = 0.05  # dashpot, fraction of critical per spring
    bend_spring_factor: float = 1.0  # c in k = c * B * w / h^3
    self_collision: bool = False
    self_collision_radius: float | None = None  # m; default max(thickness, 0.5 h)


@dataclass
class ParamRow:
    name: str
    value: float
    unit: str
    source: str
    status: str  # measured / literature / assumed


@dataclass
class ParamTable:
    rows: dict[str, ParamRow] = field(default_factory=dict)

    def value(self, name: str) -> float:
        return self.rows[name].value


VALID_STATUS = {"measured", "literature", "assumed", "derived"}


def load_param_table(path: str | Path) -> ParamTable:
    """Read a parameter CSV. Every row must carry a source and a valid status."""
    table = ParamTable()
    with open(path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if not r.get("source") or r.get("status") not in VALID_STATUS:
                raise ValueError(f"row {r.get('name')!r} needs a source and a status in {sorted(VALID_STATUS)}")
            table.rows[r["name"]] = ParamRow(r["name"], float(r["value"]), r["unit"], r["source"], r["status"])
    return table


def material_from_table(t: ParamTable) -> Material:
    return Material(
        areal_density=t.value("areal_density"),
        tensile_wale=t.value("tensile_wale"),
        tensile_course=t.value("tensile_course"),
        shear=t.value("shear"),
        bending_wale=t.value("bending_wale"),
        bending_course=t.value("bending_course"),
    )


@dataclass
class SolverConstants:
    mass: np.ndarray
    struct_k: np.ndarray
    struct_rest: np.ndarray
    shear_k: np.ndarray
    shear_rest: np.ndarray
    bend_k: np.ndarray
    bend_rest: np.ndarray
    hinge_k: np.ndarray
    hinge_rest: np.ndarray  # rest dihedral angle (0 = flat; later: knit curl)


def _dir_value(dirs: np.ndarray, wale: float, course: float, diag: float | None = None) -> np.ndarray:
    out = np.where(dirs == WALE, wale, course).astype(float)
    if diag is not None:
        out[dirs == DIAGONAL] = diag
    return out


def build_constants(mesh: ClothMesh, mat: Material, num: NumericalParams) -> SolverConstants:
    h = mesh.h
    p = mesh.positions
    K = _dir_value(mesh.struct_dir, mat.tensile_wale, mat.tensile_course)
    struct_k = (K - mat.shear) * mesh.struct_width / h
    B_bend = _dir_value(mesh.bend_dir, mat.bending_wale, mat.bending_course)
    B_hinge = _dir_value(
        mesh.hinge_dir, mat.bending_wale, mat.bending_course, np.sqrt(mat.bending_wale * mat.bending_course)
    )
    e = p[mesh.hinges[:, 1]] - p[mesh.hinges[:, 0]]
    hinge_k = B_hinge * np.einsum("ij,ij->i", e, e) / mesh.hinge_area

    def rest(pairs):
        return np.linalg.norm(p[pairs[:, 1]] - p[pairs[:, 0]], axis=1)

    return SolverConstants(
        mass=mat.areal_density * mesh.vertex_area,
        struct_k=struct_k,
        struct_rest=rest(mesh.struct),
        shear_k=np.full(len(mesh.shear), mat.shear),
        shear_rest=rest(mesh.shear),
        bend_k=num.bend_spring_factor * B_bend * mesh.bend_width / h**3,
        bend_rest=rest(mesh.bend),
        hinge_k=hinge_k,
        hinge_rest=np.zeros(len(mesh.hinges)),
    )
