"""A3: stable timestep limit. Writes results/phase1/timestep.csv and xpbd_large_steps.csv."""

import csv

import _common  # noqa: F401

from _common import OUT
from pinnal.cloth.acceptance import dt_critical, xpbd_large_step_check


def main():
    rows = [dt_critical(n, b) for n in (30, 60, 90) for b in ("springs", "dihedral")]
    with open(OUT / "timestep.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print(r)
    xs = [r for n in (30, 90) for r in xpbd_large_step_check(n)]
    with open(OUT / "xpbd_large_steps.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(xs[0]))
        w.writeheader()
        w.writerows(xs)
    for r in xs:
        print(r)


if __name__ == "__main__":
    main()
