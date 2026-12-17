"""Continuum fabric properties -> per-element solver constants.

The solver only ever sees continuum quantities (per unit width / per unit area), so the
same fabric gives the same physics at every grid resolution. Derivations for a square
grid with spacing h:

Structural springs (k = K * w / h, or F = w * T(eps) with a tension curve; w = tributary width):
    An interior grid edge carries a strip of width h, so k = K for an interior spring,
    independent of h. Since 2026-12-13 shear is angle-based (below), so it adds no tension
    and no correction is needed. (Until then the diagonal shear springs added tension,
    first G*eps, which was subtracted, then more at finite strain, which wasn't.)

Angle-based shear (k_c = G h^2 / 4 per cell corner, E = k_c s^2 / 2), since 2026-12-13:
    At each corner of each cell, with e_u the course edge and e_v the wale edge from that
    corner, s = e_u_hat . e_v_hat = sin(gamma). Four corners give G gamma^2 h^2 / 2 per
    cell, the continuum shear energy. Stretching along the wale or course keeps the corners
    square, and so does a cylindrical bend, so shear is decoupled from tension and from
    bending exactly. A diagonal spring couples them at finite strain.

Dihedral hinges (k_e = B * |e|^2 / (A1 + A2), E_e = k_e * theta^2 / 2):
    Bend the sheet into a cylinder of curvature kappa about x. In this triangulation
    every triangle in a cell row shares one normal, so only the edges along x carry an
    angle, theta = kappa*h, and there is one such edge per h^2. The energy per area is
    B*kappa^2/2, which is the continuum plate energy, so the coefficient is exactly 1.
    Hinges along the diagonals only feel twist or oblique bending; they use
    B_diag = sqrt(B_wale * B_course) (open question in NOTES.md).

    CAUTION (found in Phase 2, 2026-12-13): the cylinder check only fixes the energy of an
    imposed shape. Left free, a cantilever bends partly by folding each cell along its
    diagonal (a mesh-scale zigzag the continuum doesn't have), so dihedral bending acts
    about 30% softer than B and doesn't converge with refinement. The default is now
    grid-line bending (below); "dihedral" stays available for comparison.

Grid-line bending (k = B * w / h, E = k (1 - e1_hat . e2_hat)), the default since 2026-12-13:
    For each three consecutive nodes a, b, c on a wale or course grid line, with
    e1 = b - a and e2 = c - b. For a turn angle phi, E = k(1 - cos phi) ~ k phi^2 / 2.
    On a cylinder of curvature kappa, phi = kappa*h exactly, so the energy per area is
    B kappa^2 / 2, exact again. Any mesh-scale zigzag in z shows up as curvature along
    some grid line, so it is penalised. B_wale and B_course map directly to what
    ASTM D1388 measures along each direction. Twist (z ~ xy) puts no curvature on any grid
    line, so the diagonal hinges are kept for twist only, with B_twist = sqrt(B_wale *
    B_course) (assumed).

Skip-one bending springs (k = c * B * w / h^3, c = bend_spring_factor, assumed):
    A skip-one spring's length changes only at second order in the bend angle, so it has
    no linear bending stiffness and no consistent mapping to B exists. The scaling and c
    are a heuristic, kept so the brief's spring model can be compared with dihedral
    bending.

Poisson coupling (orthotropic membrane term, since 2026-12-16):
    psi = Psi_c(eps_c) + Psi_w(eps_w) + lam * eps_c * eps_w + G gamma^2 / 2   (per area)
    The lam term lives on the shear corners: each corner (u, o, v) owns h^2/4 of the cell
    and uses its own course edge o->u and wale edge o->v, E = lam (h^2/4) eps_c eps_w.
    Without it, stretching one way never contracts the other (Poisson ratio 0).

    Input is nu_w, the narrowing under a free-edge wale pull, and the tension curves mean
    the free-edge EN 14704-1 curves (owner decision 2026-12-16). In an ideal uniform
    free-edge pull along the wale, d psi / d eps_c = 0 gives eps_c = -lam eps_w / K_c (the
    lateral edge is in compression, where the law is linear with first slope K_c), so
    T_free(eps_w) = Psi_w'(eps_w) - (lam^2 / K_c) eps_w. The solver therefore uses
        Psi_w'(eps) = T_wale(eps) + (lam^2 / K_c) eps,   Psi_c'(eps) = T_course(eps) + (lam^2 / K_w) eps,
    which reproduces the measured curves exactly at every strain. With S_w, S_c the
    measured first slopes, nu_w = lam / K_c, and K_w = S_w + lam^2 / K_c etc., the closed form is
        K_c = S_c S_w / (S_w - S_c nu_w^2),   lam = nu_w K_c,   K_w = S_w + nu_w lam,
    valid when S_w > S_c nu_w^2. It gives nu_c = lam / K_w = nu_w S_c / S_w (Maxwell
    reciprocity nu_w / S_w = nu_c / S_c, automatically) and lam^2 < K_c K_w (the membrane
    energy is positive definite). Real clamps stop the strip ends contracting, so the
    clamped test comes out a little stiffer than T and narrows into an hourglass: that
    part is computed, not imposed.

Mass: m_i = rho_A * (lumped vertex area).
"""

from __future__ import annotations

import csv
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np

from .mesh import COURSE, DIAGONAL, WALE, ClothMesh


Knots = tuple[tuple[float, float], ...]  # ((strain, tension N/m), ...), strain > 0 increasing


def validate_knots(knots: Knots, name: str) -> None:
    """A tension curve passes through (0, 0) implicitly and must have strictly increasing
    strain and tension, so every segment slope is positive and the spring energy is convex
    in each segment."""
    if len(knots) < 1:
        raise ValueError(f"{name}: need at least one knot")
    e_prev, t_prev = 0.0, 0.0
    for e, t in knots:
        if not e > e_prev:
            raise ValueError(f"{name}: strains must be positive and strictly increasing")
        if not t > t_prev:
            raise ValueError(f"{name}: tension must be strictly increasing")
        e_prev, t_prev = e, t


def knot_slopes(knots: Knots) -> np.ndarray:
    e = np.concatenate([[0.0], [k[0] for k in knots]])
    t = np.concatenate([[0.0], [k[1] for k in knots]])
    return np.diff(t) / np.diff(e)


def poisson_coupling(S_c: float, S_w: float, nu_w: float) -> tuple[float, float, float]:
    """(K_c, K_w, lam): internal small-strain stiffnesses and the coupling coefficient (all
    N/m) that make a free-edge strip have measured first slopes S_c, S_w and narrow by
    nu_w under a wale pull. nu_w = 0 returns (S_c, S_w, 0). See the module docstring."""
    if not nu_w >= 0:
        raise ValueError("poisson_wale must be >= 0")
    if nu_w == 0:
        return S_c, S_w, 0.0
    den = S_w - S_c * nu_w**2
    if not den > 0:
        raise ValueError(f"poisson_wale {nu_w} too large: need S_w > S_c nu_w^2 ({S_w} vs {S_c * nu_w**2})")
    K_c = S_c * S_w / den
    lam = nu_w * K_c
    return K_c, S_w + nu_w * lam, lam


def corrected_knots(knots: Knots, add_slope: float) -> Knots:
    """Knots of T(eps) + add_slope * eps (the internal law behind a free-edge curve)."""
    return tuple((e, t + add_slope * e) for e, t in knots)


@dataclass(frozen=True)
class Material:
    """Continuum fabric properties.

    Tension is linear (T = K*eps) unless a curve is given for that direction. With a curve,
    T(eps) is piecewise linear through (0,0) and the knots, continues with the last slope
    beyond the last knot, and is linear with the first slope in compression (symmetric,
    owner decision 2026-12-13). `tensile_*` must then equal the curve's first slope.
    """

    areal_density: float  # kg/m^2 (GSM / 1000)
    tensile_wale: float  # N/m, small-strain tensile stiffness per unit width
    tensile_course: float  # N/m
    shear: float  # N/m, in-plane shear stiffness
    bending_wale: float  # N*m, bending rigidity for curvature along the wale
    bending_course: float  # N*m
    tension_wale: Knots | None = None
    tension_course: Knots | None = None
    poisson_wale: float = 0.0  # nu_w: free-edge narrowing under a wale pull (0 = no coupling)

    def __post_init__(self):
        for name in ("areal_density", "tensile_wale", "tensile_course", "shear", "bending_wale", "bending_course"):
            if not getattr(self, name) > 0:
                raise ValueError(f"{name} must be positive")
        for d in ("wale", "course"):
            knots = getattr(self, f"tension_{d}")
            if knots is not None:
                validate_knots(knots, f"tension_{d}")
                s0 = knot_slopes(knots)[0]
                if abs(s0 - getattr(self, f"tensile_{d}")) > 1e-9 * s0:
                    raise ValueError(f"tensile_{d} must equal the first slope of tension_{d} ({s0})")
        poisson_coupling(self.tensile_course, self.tensile_wale, self.poisson_wale)  # validates nu_w

    @property
    def has_curves(self) -> bool:
        return self.tension_wale is not None or self.tension_course is not None

    def with_tension_curves(self, wale: Knots | None, course: Knots | None) -> "Material":
        """Copy with tension curves; small-strain stiffness is taken from each curve's first slope."""
        kw = knot_slopes(wale)[0] if wale is not None else self.tensile_wale
        kc = knot_slopes(course)[0] if course is not None else self.tensile_course
        return replace(self, tensile_wale=kw, tensile_course=kc,
                       tension_wale=tuple(map(tuple, wale)) if wale is not None else None,
                       tension_course=tuple(map(tuple, course)) if course is not None else None)


def tension_eval(knots: Knots, eps: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """T(eps) (N/m), tangent slope dT/deps (N/m) and Psi(eps) = integral_0^eps T (N/m) for a
    piecewise-linear curve. Same definition as the Warp kernel `tension_curve`."""
    eps = np.asarray(eps, float)
    e = np.concatenate([[0.0], [k[0] for k in knots]])
    t = np.concatenate([[0.0], [k[1] for k in knots]])
    s = np.diff(t) / np.diff(e)
    # cumulative energy at each knot
    psi_k = np.concatenate([[0.0], np.cumsum(0.5 * (t[:-1] + t[1:]) * np.diff(e))])
    T = np.empty_like(eps)
    S = np.empty_like(eps)
    P = np.empty_like(eps)
    neg = eps <= 0
    T[neg], S[neg], P[neg] = s[0] * eps[neg], s[0], 0.5 * s[0] * eps[neg] ** 2
    pos = ~neg
    seg = np.clip(np.searchsorted(e, eps[pos], side="left") - 1, 0, len(s) - 1)
    de = eps[pos] - e[seg]
    T[pos] = t[seg] + s[seg] * de
    S[pos] = s[seg]
    P[pos] = psi_k[seg] + t[seg] * de + 0.5 * s[seg] * de**2
    return T, S, P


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
    shear_corner_k: np.ndarray  # per cell corner, G h^2 / 4 (angle-based shear)
    bend_k: np.ndarray
    bend_rest: np.ndarray
    hinge_k: np.ndarray
    hinge_rest: np.ndarray  # rest dihedral angle (0 = flat; later: knit curl)
    # nonlinear tension: struct_curve[i] = index into `curves`, or -1 for the linear law.
    # For curve springs, F = width * T(eps), and struct_k holds the small-strain tangent
    # w*T'(0)/h (used for damping and as XPBD's reference stiffness).
    struct_curve: np.ndarray = None
    curves: list = None
    struct_k_max: np.ndarray = None  # largest tangent stiffness on the curve (timestep estimate)
    # grid-line bending (bending="lines"): triples (bend[:,0], bend_mid, bend[:,1]),
    # E = line_k (1 - e1_hat . e2_hat), line_k = B_dir * w / h
    line_k: np.ndarray = None
    # Poisson coupling per cell corner, lam * h^2 / 4 (E = k eps_c eps_w); zeros when nu_w = 0
    couple_k: np.ndarray = None
    couple_rest: np.ndarray = None  # (corners, 2): rest lengths of the corner's course and wale edges


def load_tension_curves(path: str | Path, curve_id: str) -> dict[str, Knots]:
    """Read one curve (both directions) from a tension-curve CSV.

    Columns: curve_id, direction (wale|course), strain, tension_N_per_m, source, status.
    Every row needs a source and a valid status, like the parameter table.
    """
    out: dict[str, list] = {}
    with open(path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["curve_id"] != curve_id:
                continue
            if not r.get("source") or r.get("status") not in VALID_STATUS:
                raise ValueError(f"curve {curve_id!r} row needs a source and a status in {sorted(VALID_STATUS)}")
            if r["direction"] not in ("wale", "course"):
                raise ValueError(f"direction must be wale or course, got {r['direction']!r}")
            out.setdefault(r["direction"], []).append((float(r["strain"]), float(r["tension_N_per_m"])))
    if not out:
        raise KeyError(curve_id)
    return {d: tuple(sorted(k)) for d, k in out.items()}


def _dir_value(dirs: np.ndarray, wale: float, course: float, diag: float | None = None) -> np.ndarray:
    out = np.where(dirs == WALE, wale, course).astype(float)
    if diag is not None:
        out[dirs == DIAGONAL] = diag
    return out


def build_constants(mesh: ClothMesh, mat: Material, num: NumericalParams) -> SolverConstants:
    h = mesh.h
    p = mesh.positions
    # Free-edge curves -> internal law (identity when poisson_wale = 0)
    K_c, K_w, lam = poisson_coupling(mat.tensile_course, mat.tensile_wale, mat.poisson_wale)
    tw = corrected_knots(mat.tension_wale, K_w - mat.tensile_wale) if mat.tension_wale is not None else None
    tc = corrected_knots(mat.tension_course, K_c - mat.tensile_course) if mat.tension_course is not None else None
    K = _dir_value(mesh.struct_dir, K_w, K_c)
    struct_k = K * mesh.struct_width / h
    B_bend = _dir_value(mesh.bend_dir, mat.bending_wale, mat.bending_course)
    B_hinge = _dir_value(
        mesh.hinge_dir, mat.bending_wale, mat.bending_course, np.sqrt(mat.bending_wale * mat.bending_course)
    )
    e = p[mesh.hinges[:, 1]] - p[mesh.hinges[:, 0]]
    hinge_k = B_hinge * np.einsum("ij,ij->i", e, e) / mesh.hinge_area

    def rest(pairs):
        return np.linalg.norm(p[pairs[:, 1]] - p[pairs[:, 0]], axis=1)

    curves, struct_curve = [], -np.ones(len(mesh.struct), np.int64)
    struct_k_max = struct_k.copy()
    for direction, knots in ((WALE, tw), (COURSE, tc)):
        if knots is None:
            continue
        sel = mesh.struct_dir == direction
        struct_curve[sel] = len(curves)
        curves.append(knots)
        struct_k_max[sel] = knot_slopes(knots).max() * mesh.struct_width[sel] / h

    return SolverConstants(
        mass=mat.areal_density * mesh.vertex_area,
        struct_k=struct_k,
        struct_rest=rest(mesh.struct),
        shear_corner_k=np.full(len(mesh.shear_corners), mat.shear * h * h / 4),
        bend_k=num.bend_spring_factor * B_bend * mesh.bend_width / h**3,
        bend_rest=rest(mesh.bend),
        hinge_k=hinge_k,
        hinge_rest=np.zeros(len(mesh.hinges)),
        struct_curve=struct_curve,
        curves=curves,
        struct_k_max=struct_k_max,
        line_k=B_bend * mesh.bend_width / h,
        couple_k=np.full(len(mesh.shear_corners), lam * h * h / 4),
        couple_rest=np.stack([rest(mesh.shear_corners[:, [1, 0]]), rest(mesh.shear_corners[:, [1, 2]])], 1),
    )
