"""Shared plumbing for the virtual tests: configs, materials, provenance, outputs.

A virtual test is fully defined by a JSON config (fixed inputs). Its result.json carries
the config, SHA-256 hashes of every input file, the git commit and the library versions,
so a saved output can always be traced back to exactly what produced it.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import subprocess
from pathlib import Path

import numpy as np

from ..cloth.material import Material, load_param_table, load_tension_curves, material_from_table

ROOT = Path(__file__).resolve().parents[3]
TESTS = ("cusick", "stretch", "cantilever")


def load_config(path: str | Path) -> dict:
    path = Path(path)
    cfg = json.loads(path.read_text(encoding="utf-8"))
    for key in ("name", "test", "params"):
        if key not in cfg:
            raise ValueError(f"config {path.name} is missing {key!r}")
    if cfg["test"] not in TESTS:
        raise ValueError(f"unknown test {cfg['test']!r}; expected one of {TESTS}")
    cfg["_path"] = str(path.resolve())
    return cfg


def resolve(rel: str) -> Path:
    p = (ROOT / rel).resolve()
    if ROOT not in p.parents:
        raise ValueError(f"input file must live inside the repository: {rel}")
    return p


def build_material(cfg: dict) -> Material:
    if cfg.get("fabric_id"):  # a catalogue fabric: params/fabrics.csv + params/tension_curves.csv
        from ..catalog import fabric_material, load_catalog

        return fabric_material(load_catalog()[cfg["fabric_id"]])
    mat = material_from_table(load_param_table(resolve(cfg["params"])))
    tc = cfg.get("tension_curve")
    if tc:
        curves = load_tension_curves(resolve(tc["file"]), tc["id"])
        mat = mat.with_tension_curves(curves.get("wale"), curves.get("course"))
    return mat


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _git(*args: str) -> str:
    try:
        return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, timeout=10).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def provenance(cfg: dict) -> dict:
    import warp

    files = {"params": resolve(cfg["params"])}
    if cfg.get("_path"):
        files["config"] = Path(cfg["_path"])
    if cfg.get("tension_curve"):
        files["tension_curve"] = resolve(cfg["tension_curve"]["file"])
    if cfg.get("fabric_id"):
        files["tension_curve"] = resolve("params/tension_curves.csv")
        files["catalog"] = resolve("catalog/fabrics.json")
    return {
        "inputs_sha256": {k: _sha256(v) for k, v in files.items()},
        "git_commit": _git("rev-parse", "HEAD"),
        "git_dirty": bool(_git("status", "--porcelain")),
        "versions": {"python": platform.python_version(), "numpy": np.__version__, "warp": warp.__version__},
        "deterministic": "bitwise on Warp's CPU backend; GPU float atomics are not bitwise-reproducible",
    }


def _clean(obj):
    """JSON-safe copy: numpy scalars and arrays become plain floats and lists."""
    if isinstance(obj, dict):
        return {k: _clean(v) for k, v in obj.items() if not k.startswith("_")}
    if isinstance(obj, (list, tuple)):
        return [_clean(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return _clean(obj.tolist())
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    return obj


def out_dir(cfg: dict) -> Path:
    """results/phase2/<name>, or $PINNAL_RESULTS/<name> (tests use this to stay out of results/)."""
    base = Path(os.environ["PINNAL_RESULTS"]) if os.environ.get("PINNAL_RESULTS") else ROOT / "results" / "phase2"
    d = base / cfg["name"]
    d.mkdir(parents=True, exist_ok=True)
    return d


def write_result(cfg: dict, results: dict) -> Path:
    """results/phase2/<name>/result.json = {config, results, provenance}."""
    path = out_dir(cfg) / "result.json"
    doc = {"config": _clean(cfg), "results": _clean(results), "provenance": provenance(cfg)}
    path.write_text(json.dumps(doc, indent=2, sort_keys=True), encoding="utf-8")
    return path
