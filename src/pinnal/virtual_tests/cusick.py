"""Virtual Cusick drape test (ISO 9073-9, Option A geometry).

A 300 mm specimen is clamped between two 180 mm discs and drapes under gravity; the
drape coefficient is DC = (A_shadow - A_disc) / (A_specimen - A_disc).

The drape can settle into several fold patterns (8 or 9 nodes) depending on tiny
differences, so, like a lab averaging specimens, the test averages runs that differ
only in a tiny seeded out-of-plane noise (owner decision 2026-12-13). It reports mean +-
SD and the fold count of every run. A noise-free run is included as a check against
Phase 1.
"""

from __future__ import annotations

import math

import numpy as np

from ..cloth.acceptance import XPBD_DRAPE_SUBSTEPS
from ..cloth.material import NumericalParams
from ..cloth.metrics import drape_coefficient, fold_count, outline_radius
from ..cloth.scenes import CUSICK_DISC_RADIUS, cusick_preview
from ..cloth.sim import Simulator
from ..export import write_glb
from .common import build_material, out_dir

DEFAULTS = {"n": 60, "integrator": "semi_implicit", "bending": "lines", "seeds": [0, 1, 2, 3, 4],
            "noise_mm": 0.05, "include_noise_free": True, "max_time_s": 12.0}


def _one_run(cfg: dict, mat, seed: int | None) -> dict:
    num = NumericalParams()
    s = cusick_preview(cfg["n"], num.thickness)
    x0 = s.x0.copy()
    if seed is not None:
        free = np.ones(s.mesh.n_vertices, bool)
        free[s.scene.pinned] = False
        rng = np.random.default_rng(seed)
        x0[free, 2] += rng.normal(0.0, cfg["noise_mm"] * 1e-3, free.sum())
    probe = Simulator(s.mesh, mat, num, s.scene, integrator="semi_implicit", bending=cfg["bending"], dt=1.0)
    dt = 2e-3
    sub = (math.ceil(dt / (0.5 * probe.stable_dt_estimate())) if cfg["integrator"] == "semi_implicit"
           else XPBD_DRAPE_SUBSTEPS)
    sim = Simulator(s.mesh, mat, num, s.scene, integrator=cfg["integrator"], bending=cfg["bending"],
                    dt=dt, substeps=sub, x0=x0)
    settled = sim.run_until_settled(v_tol=1e-4, hold_steps=200, max_time=cfg["max_time_s"])
    x = sim.positions()
    return {"seed": seed, "settled": settled, "sim_time_s": sim.time,
            "drape_coefficient": drape_coefficient(x, s.mesh, CUSICK_DISC_RADIUS),
            "folds": fold_count(x, s.mesh), "_x": x, "_mesh": s.mesh}


def run(cfg: dict) -> dict:
    cfg = {**DEFAULTS, **cfg}
    mat = build_material(cfg)
    runs = []
    if cfg["include_noise_free"]:
        runs.append(_one_run(cfg, mat, None))
    for seed in cfg["seeds"]:
        runs.append(_one_run(cfg, mat, seed))
    seeded = [r for r in runs if r["seed"] is not None]
    dcs = np.array([r["drape_coefficient"] for r in seeded])
    folds = [r["folds"] for r in seeded]
    res = {
        "n": cfg["n"], "integrator": cfg["integrator"],
        "drape_coefficient_mean": float(dcs.mean()),
        "drape_coefficient_sd": float(dcs.std(ddof=1)) if len(dcs) > 1 else 0.0,
        "folds_per_run": folds,
        "all_settled": all(r["settled"] for r in runs),
        "runs": [{k: v for k, v in r.items() if not k.startswith("_")} for r in runs],
    }
    noise_free = [r for r in runs if r["seed"] is None]
    if noise_free:
        res["noise_free_drape_coefficient"] = noise_free[0]["drape_coefficient"]
    # outputs: glTF of the run closest to the mean, plus an outline plot
    d = out_dir(cfg)
    median = min(seeded, key=lambda r: abs(r["drape_coefficient"] - dcs.mean()))
    write_glb(d / "drape_median.glb", median["_x"], median["_mesh"].triangles, name=cfg["name"])
    _plot(cfg, runs, res, d)
    return res


def _plot(cfg, runs, res, d):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=(11, 4.8))
    ax = fig.add_subplot(1, 2, 1, projection="polar")
    th = np.linspace(-np.pi, np.pi, 360, endpoint=False) + np.pi / 360
    for r in runs:
        rr = outline_radius(r["_x"], r["_mesh"].triangles) * 1e3
        label = "noise-free" if r["seed"] is None else f"seed {r['seed']}"
        ax.plot(np.append(th, th[0]), np.append(rr, rr[0]), lw=1.2 if r["seed"] is None else 0.8,
                ls="--" if r["seed"] is None else "-", label=f"{label}: DC {r['drape_coefficient']:.3f}, {r['folds']} folds")
    ax.plot(th, np.full_like(th, CUSICK_DISC_RADIUS * 1e3), color="k", lw=0.8)
    ax.set_title("Shadow outlines (mm)")
    ax.legend(fontsize=7, loc="lower left", bbox_to_anchor=(1.05, 0.0))
    ax2 = fig.add_subplot(1, 2, 2)
    seeded = [r for r in runs if r["seed"] is not None]
    ax2.bar([str(r["seed"]) for r in seeded], [r["drape_coefficient"] for r in seeded], color="#8aa0b8")
    m, s = res["drape_coefficient_mean"], res["drape_coefficient_sd"]
    ax2.axhline(m, color="k", lw=1)
    ax2.axhspan(m - s, m + s, color="k", alpha=0.1)
    ax2.set(xlabel="seed", ylabel="drape coefficient", ylim=(0, max(0.6, m + 3 * s)),
            title=f"DC = {m:.3f} ± {s:.3f} (n={cfg['n']}, {cfg['integrator']})")
    fig.tight_layout()
    fig.savefig(d / "cusick.png", dpi=130)
    plt.close(fig)
