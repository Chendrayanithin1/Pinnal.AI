"""A1: energy over 10,000 steps (hanging sheet, 30x30). Writes results/phase1/energy.{csv,png,json}."""

import csv
import json

import _common  # noqa: F401  (sets up paths)
import matplotlib.pyplot as plt

from _common import OUT
from pinnal.cloth.acceptance import energy_run

RUNS = [
    ("semi_implicit", "dihedral", False),
    ("semi_implicit", "dihedral", True),
    ("semi_implicit", "springs", False),
    ("xpbd", "dihedral", False),
    ("xpbd", "dihedral", True),
]


def main():
    results = [energy_run(i, b, d) for i, b, d in RUNS]
    summary, fig = [], plt.figure(figsize=(9, 5))
    with open(OUT / "energy.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["run", "t_s", "E_rel_to_MgL"])
        for r in results:
            name = f"{r['integrator']}/{r['bending']}/{'damped' if r['damped'] else 'undamped'}"
            for t, e in zip(r["t"][::10], r["rel"][::10]):
                w.writerow([name, f"{t:.6g}", f"{e:.6e}"])
            plt.plot(r["t"] / r["t"][-1], r["rel"], label=f"{name} (dt={r['dt']:.2g}s x{r['substeps']})")
            summary.append({k: r[k] for k in ("integrator", "bending", "damped", "n", "dt", "substeps", "steps", "finite",
                                              "max_abs_rel_dev", "max_rel_rise", "max_rel_above_E0", "drift_over_run")})
    plt.xlabel("fraction of run (10,000 steps)")
    plt.ylabel("(E - E0) / (M g L)")
    plt.title("A1: total energy, hanging sheet 30x30")
    plt.legend(fontsize=8)
    plt.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / "energy.png", dpi=130)
    (OUT / "energy.json").write_text(json.dumps(summary, indent=2))
    for s in summary:
        print(s)


if __name__ == "__main__":
    main()
