"""Virtual cantilever bending test (ASTM D1388 Option A geometry: 25 mm wide strip).

The strip lies on a horizontal platform; the part on the platform is clamped flat (pinned
nodes standing in for ASTM's weighted slide) and the overhang L bends under its own weight.
L is bisected until the chord from the platform edge to the tip sits 41.5 deg below
horizontal. Then, per ASTM / Peirce:
    bending length c = L / 2,   B = w c^3,   w = rho_A g
The exact heavy elastica (elastica.py) gives the reference tip angle at the same L, so the
test checks the solver directly, and B_measured / B_input shows the end-to-end error.

The mesh is rebuilt for every L with a fixed number of segments along the overhang, so the
overhang varies continuously instead of in steps of h.

Two numerical choices (2026-12-13), both checked by tests:
- Narrow strip. Grid-line bending has no coupling across the width (no Poisson coupling
  in bending), so a strip a few cells wide gives the same per-width answer as the 25 mm
  ASTM strip, at a fraction of the cost. `width_cells` sets it; `width_mm` is used only
  when width_cells is None.
- Richardson extrapolation. The chord angle converges first order in h (the clamp lumps
  the root curvature into one node; measured 45.2 / 43.4 / 42.4 deg at N = 15 / 30 / 60,
  against an exact 41.5). The test therefore uses angle = 2 a(2N) - a(N), which removes
  the O(h) term.
"""

from __future__ import annotations

import math

import numpy as np

from ..cloth.energy import GRAVITY
from ..cloth.material import NumericalParams
from ..cloth.mesh import make_grid
from ..cloth.sim import Scene, Simulator
from ..export import write_glb
from . import elastica
from .common import build_material, out_dir

DEFAULTS = {"direction": "wale", "width_mm": 25.0, "width_cells": 4, "segments": 60, "richardson": True,
            "clamp_segments": 3, "angle_deg": elastica.ASTM_ANGLE_DEG, "angle_tol_deg": 0.05, "v_tol": 1e-5,
            "relax_damping": 40.0, "max_time_s": 3.0}


def settle_overhang(cfg: dict, mat, L: float, segments: int | None = None) -> dict:
    """Clamp a strip with overhang L, let it settle, and measure the edge-to-tip chord angle."""
    cfg = {**DEFAULTS, **cfg}
    segments = segments or cfg["segments"]
    h = L / segments
    if cfg["width_cells"]:
        n_w = cfg["width_cells"] + 1
    else:
        n_w = max(3, int(round(cfg["width_mm"] * 1e-3 / h)) + 1)
    n_l = segments + cfg["clamp_segments"] + 1
    width = (n_w - 1) * h
    if cfg["direction"] == "wale":  # overhang along y, bending curvature along the wale
        mesh, axis = make_grid(n_w, width, ny=n_l), 1
    elif cfg["direction"] == "course":
        mesh, axis = make_grid(n_l, (n_l - 1) * h, ny=n_w), 0
    else:
        raise ValueError(cfg["direction"])
    s = mesh.positions[:, axis] - mesh.positions[:, axis].min() - cfg["clamp_segments"] * h  # 0 at the edge
    pinned = np.nonzero(s <= 1e-9 * h)[0]
    tip = np.nonzero(np.isclose(s, s.max()))[0]
    edge = np.nonzero(np.isclose(s, 0.0, atol=1e-9 * h))[0]
    num = NumericalParams(air_damping=cfg["relax_damping"])
    scene = Scene(pinned=pinned)
    probe = Simulator(mesh, mat, num, scene, integrator="semi_implicit", dt=1.0)
    dt_step = 0.5 * probe.stable_dt_estimate()
    sim = Simulator(mesh, mat, num, scene, integrator="semi_implicit", dt=100 * dt_step, substeps=100)
    settled = sim.run_until_settled(v_tol=cfg["v_tol"], hold_steps=20, max_time=cfg["max_time_s"], check_every=5)
    x = sim.positions()
    e = x[edge].mean(axis=0)
    t = x[tip].mean(axis=0)
    horiz = t[axis] - e[axis]
    drop = e[2] - t[2]
    centre = np.isclose(mesh.positions[:, 1 - axis], np.median(mesh.positions[:, 1 - axis]), atol=0.51 * h)
    order = np.argsort(s[centre])
    profile = np.stack([x[centre][order, axis] - e[axis], e[2] - x[centre][order, 2]], 1)
    return {"L": L, "h": h, "settled": settled, "chord_angle_deg": math.degrees(math.atan2(drop, horiz)),
            "profile": profile, "_x": x, "_mesh": mesh}


def run(cfg: dict) -> dict:
    cfg = {**DEFAULTS, **cfg}
    mat = build_material(cfg)
    B = mat.bending_wale if cfg["direction"] == "wale" else mat.bending_course
    w = mat.areal_density * GRAVITY
    c0 = (B / w) ** (1 / 3)
    N = cfg["segments"]

    def measure(L):
        fine = settle_overhang(cfg, mat, L, 2 * N if cfg["richardson"] else N)
        if not cfg["richardson"]:
            return fine["chord_angle_deg"], fine["chord_angle_deg"], None, fine
        coarse = settle_overhang(cfg, mat, L, N)
        est = 2 * fine["chord_angle_deg"] - coarse["chord_angle_deg"]
        return est, fine["chord_angle_deg"], coarse["chord_angle_deg"], {**fine, "settled": fine["settled"] and coarse["settled"]}

    lo, hi = 1.5 * c0, 2.6 * c0  # elastica: about 22 deg at 1.5 c0 and 52 deg at 2.6 c0
    trace = []
    best = None
    for _ in range(30):
        mid = 0.5 * (lo + hi)
        est, a_fine, a_coarse, r = measure(mid)
        trace.append({"L_mm": mid * 1e3, "angle_deg": est, "angle_fine_deg": a_fine, "angle_coarse_deg": a_coarse,
                      "settled": r["settled"]})
        best = {**r, "angle": est, "angle_fine": a_fine, "angle_coarse": a_coarse}
        if abs(est - cfg["angle_deg"]) < cfg["angle_tol_deg"]:
            break
        if est < cfg["angle_deg"]:
            lo = mid
        else:
            hi = mid
    L = best["L"]
    exact = elastica.solve(L, B, w)
    L_exact = elastica.overhang_at_angle(B, w, cfg["angle_deg"])
    c = L / 2
    B_meas = w * c**3
    res = {
        "direction": cfg["direction"], "segments": [N, 2 * N] if cfg["richardson"] else [N],
        "width_cells": cfg["width_cells"], "h_mm_fine": best["h"] * 1e3,
        "overhang_mm": L * 1e3, "bending_length_mm": c * 1e3,
        "chord_angle_deg": best["angle"], "chord_angle_fine_deg": best["angle_fine"],
        "chord_angle_coarse_deg": best["angle_coarse"], "settled": best["settled"],
        "B_input_Nm": B, "B_measured_Nm": B_meas, "B_ratio": B_meas / B,
        "flexural_rigidity_mg_cm": B_meas / 9.80665e-8,  # 1 mg*cm = 9.80665e-8 N*m (ASTM unit)
        "elastica_angle_at_L_deg": exact["chord_angle_deg"],
        "angle_error_vs_elastica_deg": best["angle"] - exact["chord_angle_deg"],
        "elastica_overhang_mm": L_exact * 1e3,
        "bisection": trace,
        "profile_mm": (best["profile"] * 1e3).tolist(),
    }
    d = out_dir(cfg)
    write_glb(d / "cantilever.glb", best["_x"], best["_mesh"].triangles, name=cfg["name"])
    _plot(cfg, res, B, w, d)
    return res


def _plot(cfg, res, B, w, d):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # exact elastica profile at the same overhang, for comparison
    L = res["overhang_mm"] * 1e-3
    n = 200
    ratio = w / B
    sol = elastica.solve(L, B, w)
    th, dth, xs, zs = 0.0, sol["root_curvature"], [0.0], [0.0]
    hstep = L / n
    for i in range(n):  # plain Euler is enough for a plot
        s = i * hstep
        xs.append(xs[-1] + hstep * math.cos(th))
        zs.append(zs[-1] + hstep * math.sin(th))
        dth += hstep * (-ratio * (L - s) * math.cos(th))
        th += hstep * dth
    p = np.array(res["profile_mm"])
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    ax.plot(np.array(xs) * 1e3, -np.array(zs) * 1e3, "k--", lw=1, label="exact heavy elastica")
    ax.plot(p[:, 0], -p[:, 1], "o-", ms=3, label="simulation (centre line)")
    lim = np.tan(math.radians(cfg["angle_deg"]))
    ax.plot([0, p[-1, 0]], [0, -lim * p[-1, 0]], ":", color="0.4", label="41.5° line")
    ax.axhline(0, color="k", lw=0.6)
    ax.set(aspect="equal", xlabel="horizontal from edge (mm)", ylabel="height (mm)",
           title=f"{cfg['direction']}: L = {res['overhang_mm']:.1f} mm, B ratio {res['B_ratio']:.3f}")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(d / "cantilever.png", dpi=130)
    plt.close(fig)
