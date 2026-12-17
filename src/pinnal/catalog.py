"""Context layer: the fabrics Pinnal can match a request to, and their physics parameters.

catalog/fabrics.json holds descriptive attributes, used by the matcher. The physics values
come only from params/fabrics.csv and params/tension_curves.csv, where every row carries a
source and a status (hard rule 1: the LLM never supplies these numbers).
"""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass, field
from pathlib import Path

from .cloth.material import VALID_STATUS, Material, ParamRow, knot_slopes, load_tension_curves

ROOT = Path(__file__).resolve().parents[2]
CATALOG = ROOT / "catalog" / "fabrics.json"
FABRIC_PARAMS = ROOT / "params" / "fabrics.csv"
TENSION_CURVES = ROOT / "params" / "tension_curves.csv"
ATTRIBUTES = ("moisture_wicking", "quick_dry", "absorbency", "stretch", "softness", "breathability", "warmth",
              "durability")
# Shared by the catalogue and the LLM spec (prompt, validator, dataset). Extended 2026-12-16
# (owner decision) with the knits added to the catalogue; eval numbers before that used the first three.
STRUCTURES = ("single_jersey", "rib_1x1", "interlock", "pique", "fleece", "french_terry")


@dataclass
class Fabric:
    id: str
    display_name: str
    fibre: dict[str, float]
    structure: str
    gsm: float
    yarn_count_ne: float
    attributes: dict[str, float]
    end_uses: list[str]
    notes: str
    params: dict[str, ParamRow] = field(default_factory=dict)

    def value(self, name: str) -> float:
        return self.params[name].value


def _validate(f: dict) -> None:
    missing = [a for a in ATTRIBUTES if a not in f["attributes"]]
    if missing:
        raise ValueError(f"{f['id']}: missing attributes {missing}")
    if not all(0.0 <= f["attributes"][a] <= 1.0 for a in ATTRIBUTES):
        raise ValueError(f"{f['id']}: attribute scores must be in [0, 1]")
    if f["structure"] not in STRUCTURES:
        raise ValueError(f"{f['id']}: unknown structure {f['structure']!r}")
    if abs(sum(f["fibre"].values()) - 100) > 1e-6:
        raise ValueError(f"{f['id']}: fibre blend must sum to 100%")


def load_fabric_params(path: Path = FABRIC_PARAMS) -> dict[str, dict[str, ParamRow]]:
    out: dict[str, dict[str, ParamRow]] = {}
    with open(path, newline="", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            if not r.get("source") or r.get("status") not in VALID_STATUS:
                raise ValueError(f"{r['fabric_id']}.{r['name']}: needs a source and a status in {sorted(VALID_STATUS)}")
            out.setdefault(r["fabric_id"], {})[r["name"]] = ParamRow(
                r["name"], float(r["value"]), r["unit"], r["source"], r["status"])
    return out


def load_catalog(path: Path = CATALOG, params_path: Path = FABRIC_PARAMS) -> dict[str, Fabric]:
    doc = json.loads(Path(path).read_text(encoding="utf-8"))
    params = load_fabric_params(params_path)
    fabrics = {}
    for f in doc["fabrics"]:
        _validate(f)
        if f["id"] not in params:
            raise ValueError(f"{f['id']}: no rows in {params_path.name}")
        fabrics[f["id"]] = Fabric(
            id=f["id"], display_name=f["display_name"], fibre=f["fibre"], structure=f["structure"],
            gsm=f["gsm"], yarn_count_ne=f["yarn_count_ne"], attributes=f["attributes"],
            end_uses=f["end_uses"], notes=f["notes"], params=params[f["id"]])
    return fabrics


def fabric_material(fab: Fabric, curves_path: Path = TENSION_CURVES) -> Material:
    """Solver material for a catalogue fabric: tension curves from tension_curves.csv, the
    rest from fabrics.csv. Small-strain stiffness is each curve's first slope. The curves are
    free-edge EN 14704-1 curves; poisson_wale sets the narrowing (see cloth/material.py)."""
    curves = load_tension_curves(curves_path, fab.id)
    return Material(
        areal_density=fab.value("areal_density"),
        tensile_wale=float(knot_slopes(curves["wale"])[0]),
        tensile_course=float(knot_slopes(curves["course"])[0]),
        shear=fab.value("shear"),
        bending_wale=fab.value("bending_wale"),
        bending_course=fab.value("bending_course"),
        tension_wale=curves["wale"],
        tension_course=curves["course"],
        # free-edge narrowing under a wale pull (membrane Poisson coupling); 0 if not given
        poisson_wale=fab.value("poisson_wale") if "poisson_wale" in fab.params else 0.0,
    )


def parameter_provenance(fab: Fabric, curves_path: Path = TENSION_CURVES) -> list[dict]:
    """Every number behind a fabric, with its source and status (for the UI's 'where the
    numbers come from' panel)."""
    rows = [{"name": r.name, "value": r.value, "unit": r.unit, "source": r.source, "status": r.status}
            for r in fab.params.values()]
    with open(curves_path, newline="", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            if r["curve_id"] == fab.id:
                rows.append({"name": f"tension_{r['direction']}@{r['strain']}", "value": float(r["tension_N_per_m"]),
                             "unit": "N/m", "source": r["source"], "status": r["status"]})
    return rows
