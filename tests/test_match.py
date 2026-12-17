"""Matcher: deterministic, explainable choices for the demo scenarios."""

from pinnal.catalog import load_catalog
from pinnal.match import Spec, rank

CAT = load_catalog()


def best(spec):
    return rank(spec, CAT)[0].fabric_id


def test_sweat_resistant_sportswear_picks_polyester():
    s = Spec(end_use="sportswear running", wanted={"moisture_wicking": 1.0, "quick_dry": 0.9, "stretch": 0.4})
    r = rank(s, CAT)
    assert "polyester" in CAT[r[0].fabric_id].fibre  # a hydrophobic wicking knit, whichever one wins
    assert any("sweat" in reason for reason in r[0].reasons)


def test_soft_stretchy_tee_picks_cotton_elastane():
    assert best(Spec(end_use="fitted tee", wanted={"stretch": 1.0, "softness": 0.8})) == "cotton_elastane_200"


def test_basic_breathable_cotton_tee_picks_cotton_jersey():
    s = Spec(end_use="everyday t-shirt", wanted={"breathability": 1.0, "softness": 0.7, "absorbency": 0.6},
             prefer_fibres=["cotton"], avoid_fibres=["elastane"])
    assert best(s) == "cotton_jersey_180"


def test_ranking_is_deterministic_and_complete():
    s = Spec(wanted={"warmth": 1.0})
    a, b = rank(s, CAT), rank(s, CAT)
    assert [m.fabric_id for m in a] == [m.fabric_id for m in b]
    assert len(a) == len(CAT) and all(x.score >= y.score for x, y in zip(a, a[1:]))


def test_avoided_fibre_and_gsm_range_penalise():
    s = Spec(wanted={"moisture_wicking": 1.0}, avoid_fibres=["polyester"])
    assert "polyester" not in CAT[best(s)].fibre
    s2 = Spec(wanted={"moisture_wicking": 1.0}, gsm_min=190)
    pol = [m for m in rank(s2, CAT) if m.fabric_id == "polyester_interlock_170"][0]
    assert pol.breakdown["adjustments"] < 0


def test_unknown_attributes_are_ignored_not_trusted():
    """Spec fields come from an LLM: unknown keys must not crash or sway the choice."""
    s = Spec(wanted={"moisture_wicking": 1.0, "rocket_fuel": 99.0})
    assert [m.fabric_id for m in rank(s, CAT)] == [m.fabric_id for m in rank(Spec(wanted={"moisture_wicking": 1.0}), CAT)]
