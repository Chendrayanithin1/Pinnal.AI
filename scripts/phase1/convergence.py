"""A2: drape convergence 30 -> 60 -> 90 on the Cusick geometry.

Writes results/phase1/convergence.{csv,json,png}, per-run shadow images, and a glTF
mesh plus metrics JSON per run (results/phase1/meshes/) for any frontend.
"""

import csv
import json
import sys

import _common  # noqa: F401
import matplotlib.pyplot as plt
import numpy as np

from _common import OUT
from pinnal.cloth.acceptance import PROFILE_BINS, REFERENCE, convergence_verdict, drape_run, xpbd_vs_reference
from pinnal.export import write_glb, write_metrics

# reference (must pass) first; XPBD is the fast solver checked against it; springs for comparison
CONFIGS = [REFERENCE, ("xpbd", "dihedral"), ("xpbd", "springs")]


def main(configs=CONFIGS):
    runs = []
    for integ, bend in configs:
        for n in (30, 60, 90):
            r = drape_run(n, integ, bend)
            print(f"{integ}/{bend} n={n}: DC={r['drape_coefficient']:.4f} settled={r['settled']} t={r['sim_time']:.1f}s",
                  flush=True)
            tag = f"{integ}_{bend}_{n}"
            write_glb(OUT / "meshes" / f"{tag}.glb", r["x"], r["mesh"].triangles, name=tag)
            write_metrics(OUT / "meshes" / f"{tag}.json", {
                "drape_coefficient": r["drape_coefficient"], "settled": r["settled"], "n": n,
                "integrator": integ, "bending": bend, "params": "params/phase1_placeholder.csv (all assumed)"})
            runs.append(r)
    # one extra run to show the influence of self-collision
    r = drape_run(60, *REFERENCE, self_collision=True)
    print(f"{REFERENCE[0]}/{REFERENCE[1]} n=60 self-collision: DC={r['drape_coefficient']:.4f} settled={r['settled']}",
          flush=True)
    runs.append(r)

    with open(OUT / "convergence.csv", "w", newline="") as f:
        w = csv.writer(f)
        mids = 0.5 * (PROFILE_BINS[1:] + PROFILE_BINS[:-1])
        w.writerow(["integrator", "bending", "self_collision", "n", "substeps", "h_mm", "settled", "sim_time_s",
                    "drape_coefficient"] + [f"drop_mm@r={m * 1e3:.0f}mm" for m in mids])
        for r in runs:
            w.writerow([r["integrator"], r["bending"], r["self_collision"], r["n"], r["substeps"], f"{r['h_mm']:.3f}",
                        r["settled"], f"{r['sim_time']:.2f}", f"{r['drape_coefficient']:.5f}"]
                       + [f"{p * 1e3:.3f}" for p in r["profile"]])

    verdicts = {}
    for integ, bend in configs:
        sel = {r["n"]: r for r in runs if r["integrator"] == integ and r["bending"] == bend and not r["self_collision"]}
        v = convergence_verdict({n: sel[n]["drape_coefficient"] for n in (30, 60, 90)})
        edge = convergence_verdict({n: float(sel[n]["profile"][-1]) for n in (30, 60, 90)})
        v["all_settled"] = all(sel[n]["settled"] for n in (30, 60, 90))
        verdicts[f"{integ}/{bend}"] = {"drape_coefficient": v, "edge_drop": edge,
                                       "role": "reference (must pass)" if (integ, bend) == REFERENCE else "report"}
    dc90 = {(r["integrator"], r["bending"]): r["drape_coefficient"] for r in runs
            if r["n"] == 90 and not r["self_collision"]}
    verdicts["xpbd_vs_reference_n90"] = xpbd_vs_reference(dc90[("xpbd", "dihedral")], dc90[REFERENCE])
    (OUT / "convergence.json").write_text(json.dumps(verdicts, indent=2))
    print(json.dumps(verdicts, indent=2))

    # plots: DC vs n, radial profiles, top-view shadows (must-pass config)
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))
    for integ, bend in configs:
        sel = sorted((r for r in runs if r["integrator"] == integ and r["bending"] == bend and not r["self_collision"]),
                     key=lambda r: r["n"])
        ax[0].plot([r["n"] for r in sel], [r["drape_coefficient"] for r in sel], "o-", label=f"{integ}/{bend}")
        if (integ, bend) == REFERENCE:
            mids = 0.5 * (PROFILE_BINS[1:] + PROFILE_BINS[:-1]) * 1e3
            for r in sel:
                ax[1].plot(mids, -r["profile"] * 1e3, "o-", label=f"n={r['n']}")
    ax[0].set(xlabel="grid nodes across 300 mm", ylabel="drape coefficient", title="A2: DC vs resolution")
    ax[1].set(xlabel="rest radius (mm)", ylabel="height change (mm)", title=f"{REFERENCE[0]}/{REFERENCE[1]} radial profile")
    for a in ax:
        a.grid(alpha=0.3)
        a.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "convergence.png", dpi=130)

    fig, ax = plt.subplots(1, 3, figsize=(12, 4.2))
    for a, r in zip(ax, sorted((r for r in runs if (r["integrator"], r["bending"]) == REFERENCE
                                and not r["self_collision"]), key=lambda r: r["n"])):
        x, tri = r["x"], r["mesh"].triangles
        a.tripcolor(x[:, 0] * 1e3, x[:, 1] * 1e3, tri, x[:, 2] * 1e3, shading="gouraud", cmap="viridis")
        a.add_patch(plt.Circle((0, 0), 90, fill=False, color="w", lw=1))
        a.add_patch(plt.Circle((0, 0), 150, fill=False, color="k", lw=0.8, ls="--"))
        a.set(aspect="equal", xlim=(-160, 160), ylim=(-160, 160),
              title=f"n={r['n']}  DC={r['drape_coefficient']:.3f}", xlabel="x course (mm)", ylabel="y wale (mm)")
    fig.suptitle(f"{REFERENCE[0]}/{REFERENCE[1]} top view, colour = height (mm); white = support disc, dashed = flat specimen")
    fig.tight_layout()
    fig.savefig(OUT / "drape_topview.png", dpi=130)


if __name__ == "__main__":
    main()
    sys.exit(0)
