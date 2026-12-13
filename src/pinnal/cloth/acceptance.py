"""Phase 1 acceptance checks. Shared by scripts/phase1 (save outputs) and the slow tests (assert).

A1 energy:      hanging sheet pinned at two corners, released from horizontal, 10,000 steps.
A2 convergence: Cusick-geometry drape at 30, 60, 90 grid nodes, settled to |v| < 1e-4 m/s.
A3 timestep:    empirical semi-implicit stability limit vs the Gershgorin estimate.
"""

from __future__ import annotations

import math
from dataclasses import replace
from pathlib import Path

import numpy as np

from .energy import GRAVITY
from .material import Material, NumericalParams, load_param_table, material_from_table
from .metrics import drape_coefficient, radial_profile
from .scenes import CUSICK_DISC_RADIUS, CUSICK_SPECIMEN_RADIUS, cusick_preview, hanging_sheet
from .sim import Simulator

ROOT = Path(__file__).resolve().parents[3]
PLACEHOLDER_PARAMS = ROOT / "params" / "phase1_placeholder.csv"
UNDAMPED = NumericalParams(air_damping=0.0, spring_damping_ratio=0.0)
# 20 substeps (hs = 0.1 ms): the A1 energy criteria pass; 10 substeps did not (see NOTES.md)
XPBD_DT, XPBD_SUBSTEPS = 2e-3, 20
# Drape needs more: one Gauss-Seidel sweep per substep under-converges the stiff stretch
# constraints on fine meshes. At 40 substeps XPBD's DC at n=90 is within 3% of the
# semi-implicit reference (decision 2026-12-10, NOTES.md).
XPBD_DRAPE_SUBSTEPS = 40
REFERENCE = ("semi_implicit", "dihedral")  # A2 must-pass configuration
XPBD_VS_REFERENCE_TOL = 0.03
PROFILE_BINS = np.linspace(CUSICK_DISC_RADIUS, CUSICK_SPECIMEN_RADIUS, 7)


def placeholder_material() -> Material:
    return material_from_table(load_param_table(PLACEHOLDER_PARAMS))


# ---------------------------------------------------------------- A1 energy
def energy_run(integrator: str, bending: str, damped: bool, n: int = 30, steps: int = 10_000,
               dt_fraction: float = 0.5, every: int = 1) -> dict:
    mat = placeholder_material()
    num = NumericalParams() if damped else UNDAMPED
    s = hanging_sheet(n)
    if integrator == "semi_implicit":
        probe = Simulator(s.mesh, mat, num, s.scene, integrator=integrator, bending=bending, dt=1.0, substeps=1)
        dt, sub = dt_fraction * probe.stable_dt_estimate(), 1
    else:
        dt, sub = XPBD_DT, XPBD_SUBSTEPS
    sim = Simulator(s.mesh, mat, num, s.scene, integrator=integrator, bending=bending, dt=dt, substeps=sub, x0=s.x0)
    scale = float(sim.const.mass.sum()) * GRAVITY * 0.3  # M g L
    t, E = [0.0], [sim.energy().total]
    for _ in range(steps // every):
        sim.run(every)
        t.append(sim.time)
        E.append(sim.energy().total)
    t, E = np.array(t), np.array(E)
    rel = (E - E[0]) / scale
    slope = np.polyfit(t, rel, 1)[0] * (t[-1] - t[0]) if len(t) > 2 else 0.0
    return {
        "integrator": integrator, "bending": bending, "damped": damped, "n": n,
        "dt": dt, "substeps": sub, "steps": steps, "t": t, "E": E, "rel": rel,
        "finite": bool(np.all(np.isfinite(E))),
        "max_abs_rel_dev": float(np.max(np.abs(rel))),
        "max_rel_rise": float(np.max(np.diff(rel))) if len(rel) > 1 else 0.0,
        "max_rel_above_E0": float(np.max(rel)),
        "drift_over_run": float(slope),
    }


# ---------------------------------------------------------------- A3 timestep
def _blows_up(sim: Simulator, steps: int, scale: float) -> bool:
    for _ in range(steps // 100):
        sim.run(100)
        x = sim.positions()
        if not np.all(np.isfinite(x)) or np.abs(x).max() > 10.0:
            return True
        if abs(sim.energy().total) > 100 * scale:
            return True
    return False


def dt_critical(n: int, bending: str, steps: int = 2000, iters: int = 8) -> dict:
    """Bisect the undamped semi-implicit stability limit (as a multiple of the estimate)."""
    mat = placeholder_material()
    s = hanging_sheet(n)

    def make(dt):
        return Simulator(s.mesh, mat, UNDAMPED, s.scene, integrator="semi_implicit", bending=bending,
                         dt=dt, substeps=1, x0=s.x0)

    est = make(1.0).stable_dt_estimate()
    scale = float(make(1.0).const.mass.sum()) * GRAVITY * 0.3
    lo, hi = 0.5, 4.0
    if _blows_up(make(lo * est), steps, scale):
        lo = 0.0
    while not _blows_up(make(hi * est), steps, scale):
        hi *= 2
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        if _blows_up(make(mid * est), steps, scale):
            hi = mid
        else:
            lo = mid
    h = s.mesh.h
    return {"n": n, "bending": bending, "h_mm": h * 1e3, "dt_estimate": est,
            "dt_critical": lo * est, "ratio": lo, "bracket_hi": hi * est}


def _away_from_pins(mesh, pins, rings: int = 3) -> np.ndarray:
    """Mask of structural springs with both ends more than `rings` grid steps from any pin.

    The hanging sheet hangs its weight from two pinned nodes, a point load, so the strain
    at the pins is singular and grows with refinement for any correct solver. The accuracy
    metric therefore only looks at the bulk of the sheet."""
    gi = mesh.grid_ij
    near = np.zeros(mesh.n_vertices, bool)
    for p in pins:
        near |= np.max(np.abs(gi - gi[p]), axis=1) <= rings
    return ~(near[mesh.struct[:, 0]] | near[mesh.struct[:, 1]])


def _bulk_strain_run(sim, mesh, mask, sim_time: float) -> tuple[bool, float]:
    frames = max(1, int(round(sim_time / sim.dt)))
    worst, every = 0.0, max(1, frames // 50)
    for _ in range(frames // every):
        sim.run(every)
        x = sim.positions()
        if not np.all(np.isfinite(x)) or np.abs(x).max() > 10.0:
            return False, float("inf")
        L = np.linalg.norm(x[mesh.struct[mask, 1]] - x[mesh.struct[mask, 0]], axis=1)
        worst = max(worst, float(np.max(L / sim.const.struct_rest[mask] - 1)))
    return True, worst


def xpbd_large_step_check(n: int, hs_values=(5e-5, 1e-4, 2e-4, 5e-4, 1e-3, 2e-3, 5e-3, 1e-2, 1 / 60),
                          sim_time: float = 0.5) -> list[dict]:
    """XPBD's limit is accuracy, not stability: positions stay bounded at any step, but one
    sweep per substep leaves the stiff stretch constraints unsolved. For single-substep
    sizes, records the max bulk strain (springs away from the pins) during the swing, next
    to the same metric from semi-implicit Euler at half its stable step (the reference)."""
    mat = placeholder_material()
    s = hanging_sheet(n)
    mask = _away_from_pins(s.mesh, s.scene.pinned)
    probe = Simulator(s.mesh, mat, NumericalParams(), s.scene, integrator="semi_implicit", dt=1.0, substeps=1)
    ref_sim = Simulator(s.mesh, mat, NumericalParams(), s.scene, integrator="semi_implicit", bending="dihedral",
                        dt=0.5 * probe.stable_dt_estimate(), substeps=1, x0=s.x0)
    _, ref = _bulk_strain_run(ref_sim, s.mesh, mask, sim_time)
    out = []
    for hs in hs_values:
        sim = Simulator(s.mesh, mat, NumericalParams(), s.scene, integrator="xpbd", bending="dihedral",
                        dt=hs, substeps=1, x0=s.x0)
        bounded, worst = _bulk_strain_run(sim, s.mesh, mask, sim_time)
        out.append({"n": n, "hs": hs, "bounded": bounded, "max_bulk_strain": worst,
                    "reference_bulk_strain": ref, "ratio_to_reference": worst / ref if ref > 0 else float("nan")})
    return out


# ---------------------------------------------------------------- A2 convergence
def drape_run(n: int, integrator: str = "semi_implicit", bending: str = "dihedral", self_collision: bool = False,
              max_time: float = 12.0, substeps: int | None = None) -> dict:
    mat = placeholder_material()
    num = replace(NumericalParams(), self_collision=self_collision)
    s = cusick_preview(n, num.thickness)
    if integrator == "xpbd":
        dt, sub = XPBD_DT, substeps or XPBD_DRAPE_SUBSTEPS
    else:
        probe = Simulator(s.mesh, mat, num, s.scene, integrator=integrator, bending=bending, dt=1.0, substeps=1)
        dt = XPBD_DT
        sub = math.ceil(dt / (0.5 * probe.stable_dt_estimate()))
    sim = Simulator(s.mesh, mat, num, s.scene, integrator=integrator, bending=bending, dt=dt, substeps=sub, x0=s.x0)
    settled = sim.run_until_settled(v_tol=1e-4, hold_steps=200, max_time=max_time)
    x = sim.positions()
    return {
        "n": n, "integrator": integrator, "bending": bending, "self_collision": self_collision,
        "substeps": sub, "settled": settled, "sim_time": sim.time, "h_mm": s.mesh.h * 1e3,
        "drape_coefficient": drape_coefficient(x, s.mesh, CUSICK_DISC_RADIUS),
        "profile": radial_profile(x, s.mesh, PROFILE_BINS),
        "min_z": float(x[:, 2].min()),
        "x": x, "mesh": s.mesh,
    }


def convergence_verdict(values: dict[int, float], rel_tol: float = 0.02) -> dict:
    """values = {30: m30, 60: m60, 90: m90}. Pass: shrinking differences and |m60 - m90|/|m90| < tol."""
    m30, m60, m90 = values[30], values[60], values[90]
    d1, d2 = abs(m30 - m60), abs(m60 - m90)
    return {"d_30_60": d1, "d_60_90": d2, "rel_60_90": d2 / abs(m90),
            "observed_order": observed_order(m30, m60, m90),
            "shrinking": d2 < d1, "within_tol": d2 / abs(m90) < rel_tol, "pass": (d2 < d1) and (d2 / abs(m90) < rel_tol)}


def xpbd_vs_reference(dc_xpbd: float, dc_reference: float, tol: float = XPBD_VS_REFERENCE_TOL) -> dict:
    rel = abs(dc_xpbd - dc_reference) / abs(dc_reference)
    return {"xpbd": dc_xpbd, "reference": dc_reference, "rel_diff": rel, "tol": tol, "pass": rel <= tol}


def observed_order(m30: float, m60: float, m90: float) -> float:
    """p in e(h) = C h^p from three meshes with h proportional to 1/(n-1).

    Solves (m30 - m60)/(m60 - m90) = (h30^p - h60^p)/(h60^p - h90^p) by bisection on
    p in (0.05, 8). Returns nan when the differences change sign (non-monotone) or p is
    outside that range.
    """
    h = np.array([1 / 29, 1 / 59, 1 / 89])
    d1, d2 = m30 - m60, m60 - m90
    if d2 == 0 or d1 / d2 <= 0:
        return float("nan")
    target = d1 / d2

    def f(p):
        hp = h**p
        return (hp[0] - hp[1]) / (hp[1] - hp[2]) - target

    lo, hi = 0.05, 8.0
    if f(lo) * f(hi) > 0:
        return float("nan")
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if f(lo) * f(mid) <= 0:
            hi = mid
        else:
            lo = mid
    return 0.5 * (lo + hi)
