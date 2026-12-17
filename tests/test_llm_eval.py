"""Spec validator, dataset and eval harness (no model needed)."""

import json

import pytest

from pinnal.llm import dataset
from pinnal.llm.evaluate import bootstrap_ci, evaluate, markdown_table, mcnemar_exact, score_arm
from pinnal.llm.prompt import FEW_SHOT, messages
from pinnal.llm.spec_format import extract_json, parse_model_output, validate

GOOD = {"end_use": "sportswear", "wanted": {"moisture_wicking": 1.0}, "prefer_fibres": [], "avoid_fibres": [],
        "prefer_structure": None, "gsm_min": None, "gsm_max": None, "needs_followup": False,
        "followup_question": None}


def test_validator_accepts_good_and_normalises():
    spec, errs = validate(dict(GOOD, gsm_min=170, gsm_max=190))
    assert not errs and spec["gsm_min"] == 170.0


@pytest.mark.parametrize("patch", [
    {"end_use": "rocket"}, {"wanted": {"moisture_wicking": 0.7}}, {"wanted": {"flying": 1.0}},
    {"prefer_fibres": ["silk"]}, {"prefer_fibres": ["cotton"], "avoid_fibres": ["cotton"]},
    {"gsm_min": 500}, {"gsm_min": 200, "gsm_max": 150}, {"prefer_structure": "interlock", "gsm_max": 140},
    {"needs_followup": True}, {"followup_question": "why?"}, {"gsm_min": True}, {"extra": 1},
])
def test_validator_rejects_bad(patch):
    spec, errs = validate(dict(GOOD, **patch))
    assert spec is None and errs


def test_extract_json_handles_fences_and_prose():
    txt = 'Sure! ```json\n{"a": {"b": "}"}}\n``` hope that helps'
    assert json.loads(extract_json(txt)) == {"a": {"b": "}"}}
    assert parse_model_output("no json here")[0] is None
    assert parse_model_output("{bad json}")[0] is None


def test_prompt_and_few_shot_are_valid():
    for _, spec in FEW_SHOT:
        assert validate(spec)[1] == []
    m = messages("x" * 5000, few_shot=True)
    assert m[0]["role"] == "system" and len(m) == 2 + 2 * len(FEW_SHOT) and len(m[-1]["content"]) == 1000


def test_dataset_is_deterministic_valid_and_leak_free():
    a = dataset.build(n_train=120, n_val=20, n_test=60)
    b = dataset.build(n_train=120, n_val=20, n_test=60)
    assert a == b
    train_q = {r["query"].lower() for r in a["train"]}
    assert not any(r["query"].lower() in train_q for r in a["test"])
    for split in a.values():
        for r in split:
            assert validate(r["spec"])[1] == []
            assert (r["gold_fabric"] is None) == r["spec"]["needs_followup"]


def test_scoring_perfect_wrong_and_invalid():
    gold = dataset.build(n_train=10, n_val=2, n_test=40)["test"]
    perfect = {g["id"]: {"output": json.dumps(g["spec"]), "latency_s": 1.0} for g in gold}
    s = score_arm(gold, perfect)
    assert s["valid_json"] == s["exact_spec"] == s["fabric_top1"] == 1.0 and s["wanted_f1"] == 1.0
    junk = {g["id"]: {"output": "I think polyester", "latency_s": 1.0} for g in gold}
    s = score_arm(gold, junk)
    assert s["valid_json"] == 0 and s["fabric_top1"] == 0 and s["wanted_f1"] == 0
    assert s["invalid_reasons"]["no JSON object found"] == len(gold)
    lo, hi = bootstrap_ci([{"ok": True}] * 30 + [{"ok": False}] * 10, "ok")
    assert lo < 0.75 < hi


def test_mcnemar_exact_matches_binomial():
    # 10 discordant pairs split 9 / 1: two-sided p = 2 * (C(10,0) + C(10,1)) / 2^10 = 22/1024
    a = [True] * 9 + [False] * 1 + [True] * 20
    b = [False] * 9 + [True] * 1 + [True] * 20
    r = mcnemar_exact(a, b)
    assert (r["a_only"], r["b_only"]) == (9, 1)
    assert r["p_value"] == pytest.approx(22 / 1024)
    assert mcnemar_exact([True, False], [True, False])["p_value"] == 1.0


def test_folder_of_arms_end_to_end(tmp_path):
    """Per-arm prediction and stats files, as the notebook writes them: a perfect arm, a
    half-right arm and a broken arm, scored together with efficiency, errors and pairwise tests."""
    data = dataset.build(n_train=10, n_val=2, n_test=60)
    test_path = tmp_path / "test.jsonl"
    test_path.write_text("".join(json.dumps(r) + "\n" for r in data["test"]))
    res = tmp_path / "res"
    res.mkdir()

    def write(arm, fn, trainable):
        with open(res / f"pred_{arm}.jsonl", "w") as f:
            for i, g in enumerate(data["test"]):
                f.write(json.dumps({"id": g["id"], "arm": arm, "output": fn(i, g), "latency_s": 0.5}) + "\n")
        (res / f"stats_{arm}.json").write_text(json.dumps(
            {"arm": arm, "method": "lora", "trainable_params": trainable, "total_params": 3_000_000_000,
             "train_minutes": 12.0, "peak_gpu_gb": 9.5, "adapter_mb": 60.0}))

    write("qlora_r16", lambda i, g: json.dumps(g["spec"]), 15_000_000)

    def half(i, g):
        if i % 2:
            return json.dumps(g["spec"])
        s = dict(g["spec"], wanted={"warmth": 1.0}, end_use="base_layer", needs_followup=False,
                 followup_question=None)
        return json.dumps(s)

    write("ia3", half, 400_000)
    write("base_zero_shot", lambda i, g: "Polyester is best.", 0)
    rep = evaluate(test_path, res)
    assert list(a for a in rep if not a.startswith("_")) == ["base_zero_shot", "ia3", "qlora_r16"]
    assert rep["qlora_r16"]["fabric_top1"] == 1.0 and rep["base_zero_shot"]["valid_json"] == 0
    assert rep["base_zero_shot"]["errors"]["invalid_output"] == 60
    assert rep["ia3"]["errors"]["wrong_end_use"] > 0
    assert rep["_pairwise_fabric_top1"]["base_zero_shot vs qlora_r16"]["p_value"] < 0.05
    md = markdown_table(rep)
    assert "Efficiency" in md and "Error taxonomy" in md and "McNemar" in md and "0.013%" in md
