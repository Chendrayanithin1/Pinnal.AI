"""Precompute the demo results for each catalogue fabric (run one fabric at a time; slow).

    .venv\\Scripts\\python.exe scripts\\precompute_demo.py cotton_jersey_180
    .venv\\Scripts\\python.exe scripts\\precompute_demo.py --wicking-only     (seconds, all fabrics)

Per fabric, writes demo_assets/<fabric_id>/:
  drape_median.glb          3D Cusick drape (the run closest to the mean)
  cusick.png, result.json   drape coefficient mean +- SD over 5 seeded runs, folds per run
  stretch.json              clamped force-extension + width curves, wale and course (EN 14704-1
                            geometry), with a roller-grip check of the membrane model
  stretch_frames_*.json     strip shape at each extension step (for the app's animation)
  wicking.json, wick_*.png  drop spread frames (0-60 s) and wetted area / axes over time
  summary.json              everything the app shows, with provenance

Estimated time on the i5-8265U laptop: about 25 min for the drape and 20 min for stretch
per fabric. Wicking takes seconds.
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
ASSETS = ROOT / "demo_assets"
os.environ["PINNAL_RESULTS"] = str(ASSETS)  # virtual tests write under demo_assets/<name>

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from pinnal.catalog import load_catalog, parameter_provenance  # noqa: E402
from pinnal.virtual_tests import cusick, stretch  # noqa: E402
from pinnal.virtual_tests.common import provenance  # noqa: E402
from pinnal.water.wicking import WickParams, simulate_drop  # noqa: E402


BG = "#0e1013"       # app workspace
FABRIC = "#2b3038"   # dry fabric: neutral, so only water carries the field colour
INK2 = "#9aa3ad"


def render_wick_frame(S: np.ndarray, size_mm: float, t: float, path: Path) -> None:
    """An engineering field plot of one saturation frame: the dry swatch in neutral grey,
    saturation on the app's shared scale (viridis, 0-100 %) only where the fabric is wet,
    isolines at 5 / 25 / 50 %, and axes in millimetres (x = course, y = wale)."""
    half = size_mm / 2
    fig = plt.figure(figsize=(6.4, 6.4), dpi=100, facecolor=BG)
    ax = fig.add_axes([0.13, 0.11, 0.84, 0.84], facecolor=FABRIC)
    s = np.clip(S.T, 0, 1)  # rows = wale (y), cols = course (x)
    wet = np.ma.masked_less(s, 0.02)
    ax.imshow(wet, origin="lower", extent=(-half, half, -half, half), cmap="viridis", vmin=0, vmax=1,
              interpolation="bicubic")
    x = np.linspace(-half, half, s.shape[1])
    if s.max() > 0.05:
        cs = ax.contour(x, x, s, levels=[0.05, 0.25, 0.5], colors=["#ffffff"], linewidths=[1.4, 0.8, 0.8],
                        alpha=0.9)
        ax.clabel(cs, fmt={0.05: "5%", 0.25: "25%", 0.5: "50%"}, fontsize=9, colors="#ffffff")
    ax.set_xlim(-half, half)
    ax.set_ylim(-half, half)
    ax.set_xticks(np.arange(-75, 76, 25))
    ax.set_yticks(np.arange(-75, 76, 25))
    ax.tick_params(colors=INK2, labelsize=11, length=4)
    for sp in ax.spines.values():
        sp.set_color("#3a414b")
    ax.set_xlabel("course (mm)", color=INK2, fontsize=12)
    ax.set_ylabel("wale (mm)", color=INK2, fontsize=12)
    ax.grid(color="#3a414b", linewidth=0.5, alpha=0.6)
    ax.set_axisbelow(False)
    fig.savefig(path, facecolor=BG)
    plt.close(fig)


def wicking(fab, out: Path) -> dict:
    p = WickParams(fab.value("wick_D0_wale"), fab.value("wick_D0_course"), fab.value("water_capacity"))
    # n=151: finer than the 101-node default, so the wet front is smooth at display size
    r = simulate_drop(p, drop_mass_kg=1e-4, size=0.15, n=151, t_end=60.0, frame_dt=2.0)
    for i, S in enumerate(r.frames):
        render_wick_frame(S, 150.0, r.times[i], out / f"wick_{i:02d}.png")
    data = {"times_s": r.times.tolist(), "area_mm2": r.area_mm2.tolist(),
            "axis_wale_mm": r.axis_wale_mm.tolist(), "axis_course_mm": r.axis_course_mm.tolist(),
            "frames": [f"wick_{i:02d}.png" for i in range(len(r.frames))], "swatch_mm": 150, "drop_ml": 0.1,
            "params": {"D_wale": p.D_wale, "D_course": p.D_course, "capacity": p.capacity, "m": p.m}}
    (out / "wicking.json").write_text(json.dumps(data, indent=1))
    return data


def run_fabric(fid: str, wicking_only: bool = False, only: str | None = None) -> None:
    fab = load_catalog()[fid]
    out = ASSETS / f"demo_{fid}"
    out.mkdir(parents=True, exist_ok=True)
    summary_path = out / "summary.json"
    summary = json.loads(summary_path.read_text()) if summary_path.exists() else {}
    t0 = time.time()
    summary["wicking"] = wicking(fab, out)
    print(f"{fid}: wicking done ({time.time() - t0:.0f} s)", flush=True)
    base = {"name": f"demo_{fid}", "test": "cusick", "fabric_id": fid, "params": "params/fabrics.csv"}
    if not wicking_only and only != "stretch":
        t0 = time.time()
        res = cusick.run({**base, "n": 60, "seeds": [0, 1, 2, 3, 4], "include_noise_free": False})
        summary["drape"] = {k: res[k] for k in ("drape_coefficient_mean", "drape_coefficient_sd", "folds_per_run",
                                                 "all_settled", "n")}
        summary["drape"]["glb"] = "drape_median.glb"
        print(f"{fid}: drape DC {res['drape_coefficient_mean']:.3f} ± {res['drape_coefficient_sd']:.3f} "
              f"({(time.time() - t0) / 60:.0f} min)", flush=True)
    if not wicking_only and only != "drape":
        t0 = time.time()
        curves = {}
        for d in ("wale", "course"):
            cfg = {**base, "test": "stretch", "direction": d, "step_pct": 5}
            c = stretch.stretch_curve(cfg, grips="clamped", keep_frames=True)  # the EN 14704-1 test
            r = stretch.stretch_curve(cfg, grips="roller")  # ideal uniaxial: validates the membrane
            curves[d] = {k: c[k] for k in ("extension_pct", "force_N", "force_per_width_N_per_m",
                                           "input_tension_N_per_m", "mid_width_mm", "ideal_width_mm",
                                           "poisson_ratio", "width_mm", "gauge_mm", "all_settled")}
            T = np.array(r["input_tension_N_per_m"][1:])
            curves[d]["roller_check"] = {
                "max_rel_force_err": float(np.max(np.abs(np.array(r["force_per_width_N_per_m"][1:]) - T) / T)),
                "max_width_err_mm": float(np.max(np.abs(np.array(r["mid_width_mm"]) - np.array(r["ideal_width_mm"])))),
                "all_settled": r["all_settled"]}
            # strip shape at every step for the app's animation: in-plane positions in mm
            # (z stays 0: gravity off, planar), triangles once
            frames = {"extension_pct": c["extension_pct"], "triangles": c["_mesh"].triangles.tolist(),
                      "rest_h_mm": c["h_mm"],
                      "frames": [np.round(x[:, :2] * 1e3, 3).tolist() for x in c["_frames"]]}
            (out / f"stretch_frames_{d}.json").write_text(json.dumps(frames, separators=(",", ":")))
            curves[d]["frames"] = f"stretch_frames_{d}.json"
        (out / "stretch.json").write_text(json.dumps(curves, indent=1))
        summary["stretch"] = curves
        print(f"{fid}: stretch done ({(time.time() - t0) / 60:.0f} min)", flush=True)
    summary["fabric"] = {"id": fab.id, "display_name": fab.display_name, "gsm": fab.gsm, "structure": fab.structure,
                         "fibre": fab.fibre, "yarn_count_ne": fab.yarn_count_ne, "notes": fab.notes}
    summary["parameters"] = parameter_provenance(fab)
    summary["provenance"] = provenance({"params": "params/fabrics.csv", "fabric_id": fid})
    summary["simulated_offline"] = True
    summary_path.write_text(json.dumps(summary, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("fabrics", nargs="*", help="fabric ids (default: all)")
    ap.add_argument("--wicking-only", action="store_true")
    ap.add_argument("--only", choices=["stretch", "drape"], help="run just one of the slow tests")
    a = ap.parse_args()
    for fid in a.fabrics or list(load_catalog()):
        run_fabric(fid, a.wicking_only, a.only)


if __name__ == "__main__":
    main()
