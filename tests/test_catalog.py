"""Context layer: catalogue and per-fabric parameter tables."""

import json

import pytest

from pinnal.catalog import load_catalog, fabric_material, load_fabric_params, parameter_provenance

IDS = {"cotton_jersey_180", "cotton_elastane_200", "polyester_interlock_170",  # V0
       "cotton_elastane_rib_220", "cotton_pique_200", "cotton_poly_fleece_300",  # added 2026-12-16
       "cotton_elastane_french_terry_340", "cotton_modal_jersey_160", "polyester_elastane_jersey_180"}


def test_catalog_loads_every_fabric_with_params():
    cat = load_catalog()
    assert set(cat) == IDS
    for f in cat.values():
        assert f.value("areal_density") == pytest.approx(f.gsm / 1000)


@pytest.mark.parametrize("fid", sorted(IDS))
def test_every_fabric_builds_a_valid_material(fid):
    fab = load_catalog()[fid]
    m = fabric_material(fab)
    assert m.tension_wale is not None and m.tension_course is not None
    assert m.areal_density == pytest.approx(fab.gsm / 1000)


def test_every_number_has_source_and_status():
    for fid in IDS:
        rows = parameter_provenance(load_catalog()[fid])
        assert rows and all(r["source"] and r["status"] in {"measured", "literature", "assumed", "derived"}
                            for r in rows)


def test_bad_tables_are_rejected(tmp_path):
    bad = tmp_path / "p.csv"
    bad.write_text("fabric_id,name,value,unit,source,status\nx,shear,1,N/m,,assumed\n")
    with pytest.raises(ValueError):
        load_fabric_params(bad)
    doc = json.loads((load_catalog.__globals__["CATALOG"]).read_text())
    doc["fabrics"][0]["attributes"]["stretch"] = 1.5
    p = tmp_path / "c.json"
    p.write_text(json.dumps(doc))
    with pytest.raises(ValueError):
        load_catalog(p)
