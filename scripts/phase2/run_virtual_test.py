"""Run one virtual test from its config. Fixed inputs in, saved outputs out.

    .venv\\Scripts\\python.exe scripts\\phase2\\run_virtual_test.py configs\\phase2\\cusick_placeholder.json

Writes results/phase2/<name>/result.json (config + results + provenance) plus the test's
CSV, PNG and glTF files.
"""

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from pinnal.virtual_tests import cantilever, cusick, stretch  # noqa: E402
from pinnal.virtual_tests.common import load_config, write_result  # noqa: E402

RUNNERS = {"cusick": cusick.run, "stretch": stretch.run, "cantilever": cantilever.run}
HEADLINE = {
    "cusick": ("drape_coefficient_mean", "drape_coefficient_sd", "folds_per_run", "noise_free_drape_coefficient"),
    "stretch": ("lateral_lock_check",),
    "cantilever": ("overhang_mm", "chord_angle_deg", "angle_error_vs_elastica_deg", "B_ratio",
                   "flexural_rigidity_mg_cm"),
}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("config", nargs="+", help="one or more config JSON files")
    args = ap.parse_args(argv)
    for path in args.config:
        cfg = load_config(path)
        t0 = time.perf_counter()
        res = RUNNERS[cfg["test"]](cfg)
        out = write_result(cfg, res)
        summary = {k: res.get(k) for k in HEADLINE[cfg["test"]] if k in res}
        print(f"{cfg['name']}: {json.dumps(summary, default=float)}  ({time.perf_counter() - t0:.0f} s) -> {out}",
              flush=True)


if __name__ == "__main__":
    main()
