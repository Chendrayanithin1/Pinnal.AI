"""Phase 2 virtual tests: plumbing (fast) and acceptance (slow, pytest -m slow)."""

import json
from pathlib import Path

import numpy as np
import pytest

from pinnal.cloth import acceptance as A
from pinnal.virtual_tests import cantilever, cusick, elastica, stretch
from pinnal.virtual_tests.common import build_material, load_config, provenance, resolve, write_result

ROOT = Path(__file__).resolve().parents[1]
CFG = ROOT / "configs" / "phase2"


@pytest.fixture(autouse=True)
def results_in_tmp(tmp_path, monkeypatch):
    monkeypatch.setenv("PINNAL_RESULTS", str(tmp_path / "results"))


def cfg(config_name, **over):
    c = load_config(CFG / f"{config_name}.json")
    c.update(over)
    return c


# ---------------------------------------------------------------- plumbing (fast)
def test_configs_load_and_validate(tmp_path):
    for p in CFG.glob("*.json"):
        c = load_config(p)
        build_material(c)
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"name": "x", "test": "nope", "params": "params/phase1_placeholder.csv"}))
    with pytest.raises(ValueError):
        load_config(bad)
    bad.write_text(json.dumps({"name": "x", "test": "cusick"}))
    with pytest.raises(ValueError):
        load_config(bad)


def test_inputs_must_live_in_the_repo():
    with pytest.raises(ValueError):
        resolve("../outside.csv")


def test_material_from_config_has_curves():
    m = build_material(cfg("stretch_wale"))
    assert m.tension_wale is not None and m.tension_course is not None
    assert m.tensile_course == pytest.approx(80.0)


def test_provenance_and_result_file(tmp_path):
    c = cfg("cantilever_wale")
    p = provenance(c)
    assert set(p["inputs_sha256"]) == {"config", "params"}
    assert len(p["inputs_sha256"]["params"]) == 64
    out = write_result(c, {"x": np.float64(1.5), "arr": np.arange(3), "_private": 1})
    doc = json.loads(out.read_text())
    assert doc["results"] == {"x": 1.5, "arr": [0, 1, 2]}
    assert "_path" not in doc["config"]


def _same(a, b):
    """Recursive equality of result dicts (exact: the CPU backend is deterministic)."""
    assert json.dumps(a, sort_keys=True, default=float) == json.dumps(b, sort_keys=True, default=float)


def test_small_runs_are_repeatable():
    s = cfg("stretch_wale", name="t_s", h_mm=10.0, max_extension_pct=4, step_pct=2, lateral_lock=False)
    _same(stretch.run(s), stretch.run(s))
    k = cfg("cantilever_wale", name="t_k", segments=8, richardson=False, angle_tol_deg=1.0)
    _same(cantilever.run(k), cantilever.run(k))
    d = cfg("cusick_placeholder", name="t_c", n=20, seeds=[0], include_noise_free=False, max_time_s=1.0)
    _same(cusick.run(d), cusick.run(d))


def test_lateral_lock_follows_input_curve_small_strain():
    s = cfg("stretch_wale", name="t_l", h_mm=10.0, max_extension_pct=6, step_pct=3)
    c = stretch.stretch_curve(s, lateral_lock=True)
    assert stretch.lock_error(c)["max_rel_err_to_20pct"] < 0.02
    assert all(abs(w - c["width_mm"]) < 1e-9 for w in c["mid_width_mm"])  # no contraction


def test_narrow_strip_equals_full_width_cantilever():
    """Grid-line bending has no width coupling, so a 4-cell strip gives the per-width answer
    of the 25 mm strip."""
    k = cfg("cantilever_wale", name="t_w", segments=12)
    mat = build_material(k)
    L = elastica.overhang_at_angle(mat.bending_wale, mat.areal_density * 9.81)
    narrow = cantilever.settle_overhang({**k, "width_cells": 4}, mat, L, 12)["chord_angle_deg"]
    full = cantilever.settle_overhang({**k, "width_cells": None}, mat, L, 12)["chord_angle_deg"]
    assert narrow == pytest.approx(full, abs=0.05)


# ---------------------------------------------------------------- acceptance (slow)
@pytest.mark.slow
def test_P2_cusick_reports_spread_and_matches_phase1_reference():
    c = cfg("cusick_placeholder", name="acc_cusick")
    res = cusick.run(c)
    assert res["all_settled"]
    assert len(res["folds_per_run"]) == 5 and all(f > 0 for f in res["folds_per_run"])
    assert 0 < res["drape_coefficient_sd"] < 0.05
    # the noise-free run is exactly the Phase 1 reference drape at n=60
    ref = A.drape_run(60, *A.REFERENCE)["drape_coefficient"]
    assert res["noise_free_drape_coefficient"] == pytest.approx(ref, abs=1e-12)


@pytest.mark.slow
@pytest.mark.parametrize("direction", ["wale", "course"])
def test_P2_stretch_lock_reproduces_input_curve(direction):
    c = cfg(f"stretch_{direction}", name=f"acc_lock_{direction}")
    lk = stretch.stretch_curve(c, lateral_lock=True)
    assert lk["all_settled"]
    assert stretch.lock_error(lk)["max_rel_err_to_20pct"] < 0.02


@pytest.mark.slow
def test_P2_stretch_free_curve_converges():
    f60 = {}
    for h in (5.0, 2.5, 5 / 3):
        c = cfg("stretch_wale", name="acc_conv", step_pct=5, lateral_lock=False)
        r = stretch.stretch_curve(c, lateral_lock=False, h_mm=h)
        assert r["all_settled"]
        f60[h] = r["force_per_width_N_per_m"][-1]
    a, b, c3 = f60[5.0], f60[2.5], f60[5 / 3]
    assert abs(b - c3) < abs(a - b) or abs(b - c3) < 1e-3 * abs(c3)
    assert abs(b - c3) / abs(c3) < 0.02


@pytest.mark.slow
@pytest.mark.parametrize("direction", ["wale", "course"])
def test_P2_cantilever_matches_elastica(direction):
    res = cantilever.run(cfg(f"cantilever_{direction}", name=f"acc_cant_{direction}"))
    assert res["settled"]
    assert abs(res["angle_error_vs_elastica_deg"]) < 0.5
    assert res["B_ratio"] == pytest.approx(1.0, abs=0.03)
