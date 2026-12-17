"""Query -> spec dataset for the base vs few-shot vs LoRA evaluation.

Queries are composed from phrase pools (opener, end use, property modifiers, fibre clause,
structure, weight). Every pool is split into TRAIN and TEST wordings, and the test set uses
only TEST wordings, so the test measures generalisation to unseen phrasings rather than
memorised templates. Gold specs come from deterministic rules that mirror the prompt's
guidance (prompt.SYSTEM); no LLM is involved in labelling. Gold fabrics come from the
deterministic matcher applied to the gold spec.

Usage:  python -m pinnal.llm.dataset   (writes data/llm/{train,val,test}.jsonl and prompt.json)
"""

from __future__ import annotations

import json
import random
from pathlib import Path

from ..catalog import load_catalog
from ..match import rank
from .prompt import FEW_SHOT, SYSTEM
from .spec_format import to_match_spec, validate

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "data" / "llm"

# (train wordings, test wordings)
OPENERS = (
    ["I need", "Looking for", "Can you suggest", "We want", "Please recommend", "Need", "Suggest", "We're after"],
    ["Could you find me", "What would you use for", "Help me pick", "I'm sourcing", "Any recommendation for"],
)
END_USE = {
    "sportswear": (["sportswear", "gym t-shirts", "running tops", "football jerseys",
                    "activewear", "training tees"],
                   ["cycling jerseys", "workout gear", "a sports kit", "athletic wear"]),
    "everyday": (["everyday t-shirts", "a basic tee", "casual tops", "daily wear tees"],
                 ["regular crew-neck tees", "a simple everyday shirt", "casual t-shirts"]),
    "fitted_stretch": (["leggings", "fitted tees", "yoga pants", "athleisure tops"],
                       ["bodycon dresses", "slim-fit tops", "figure-hugging tops"]),
    "loungewear": (["pyjamas", "loungewear", "sleepwear"],
                   ["night suits", "lounge pants", "home wear"]),
    "base_layer": (["a winter base layer", "thermal innerwear", "a warm base layer"],
                   ["cold-weather undershirts", "thermal tops"]),
    "uniform": (["school uniforms", "workwear polos", "staff uniforms"],
                ["factory work shirts", "corporate uniform tees"]),
}
END_USE_DEFAULTS = {
    "sportswear": {"moisture_wicking": 1.0, "quick_dry": 1.0, "stretch": 0.5, "breathability": 0.5},
    "everyday": {"breathability": 1.0, "softness": 0.5, "absorbency": 0.5},
    "fitted_stretch": {"stretch": 1.0, "softness": 0.5},
    "loungewear": {"softness": 1.0, "breathability": 0.5},
    "base_layer": {"warmth": 1.0, "moisture_wicking": 0.5},
    "uniform": {"durability": 1.0, "quick_dry": 0.5},
    "unspecified": {},
}
MODIFIERS = {
    "moisture_wicking": (["sweat-wicking", "moisture-wicking", "sweat resistant", "that keeps me dry"],
                         ["that pulls sweat away", "anti-sweat", "that won't get soaked with sweat"]),
    "quick_dry": (["quick-drying", "fast drying"], ["that dries in no time", "rapid-dry"]),
    "stretch": (["stretchy", "four-way stretch", "flexible"], ["with lots of give", "elastic"]),
    "softness": (["soft", "gentle on the skin", "comfy"], ["super soft", "smooth-feeling"]),
    "breathability": (["breathable", "airy"], ["that lets air through", "cool for summer"]),
    "absorbency": (["absorbent"], ["that soaks up moisture"]),
    "warmth": (["warm", "cosy"], ["that keeps the cold out", "insulating"]),
    "durability": (["durable", "hard-wearing"], ["long-lasting", "tough"]),
}
FIBRE_CLAUSES = [
    # (train, test, prefer, avoid)
    (["in cotton", "pure cotton", "100% cotton"], ["made of cotton", "all-cotton"], ["cotton"], []),
    (["no polyester", "without polyester"], ["avoid polyester", "polyester-free"], [], ["polyester"]),
    (["natural fibres only"], ["only natural fibres, no synthetics"], [], ["elastane", "polyester"]),
    (["with elastane", "with spandex"], ["with some lycra", "elastane blend"], ["elastane"], []),
    (["no cotton"], ["cotton-free"], [], ["cotton"]),
    (["in polyester"], ["polyester based"], ["polyester"], []),
    (["with modal", "modal blend"], ["modal rich", "with some modal"], ["modal"], []),
    (["no modal"], ["modal-free"], [], ["modal"]),
]
STRUCTURE_CLAUSES = [
    (["interlock", "double knit interlock"], ["an interlock knit"], "interlock"),
    (["single jersey", "jersey knit"], ["plain jersey"], "single_jersey"),
    (["1x1 rib"], ["rib knit"], "rib_1x1"),
    (["pique", "pique knit"], ["a honeycomb pique", "lacoste pique"], "pique"),
    (["fleece", "brushed fleece"], ["a fleece-back knit", "brushed loopback"], "fleece"),
    (["french terry", "loopback terry"], ["looped-back terry", "a french terry knit"], "french_terry"),
]
# Loopback knits (fleece, French terry) are heavy: never "lightweight", and explicit weights
# are drawn from their real range so a gold spec never pairs fleece with 140 GSM.
HEAVY_KNITS = ("fleece", "french_terry")
VAGUE = (
    ["I need some fabric", "What fabric do you have?", "Suggest a good fabric", "We're starting a brand, help",
     "Need a material", "Recommend something nice"],
    ["Which fabric is best?", "Can you help me choose a material?", "I want to make clothes", "Any good fabric?"],
)
FOLLOWUP = "What will the garment be used for, and what should the fabric feel or perform like?"


def _gsm_clause(rng: random.Random, split: int, structure: str | None):
    kind = rng.choice(["explicit", "explicit", "light", "heavy"])
    if kind == "light" and structure not in ("interlock", *HEAVY_KNITS):
        return (["lightweight", "light"], ["thin", "featherweight"])[split][rng.randrange(1 + (split == 0))], None, 160.0
    if kind == "heavy":
        return (["heavyweight", "heavy"], ["thick", "chunky"])[split][rng.randrange(2)], 220.0, None
    lo, hi = (240, 360) if structure in HEAVY_KNITS else (160 if structure == "interlock" else 120, 260)
    n = rng.randrange(lo, hi, 10)
    fmt = (["{n} GSM", "{n} gsm", "around {n} GSM"], ["{n}g/m2", "roughly {n} grams per square metre"])[split]
    return rng.choice(fmt).format(n=n), float(n - 10), float(n + 10)


def make_example(rng: random.Random, split: int) -> dict:
    """split 0 = train wordings, 1 = test wordings."""
    spec = {"end_use": "unspecified", "wanted": {}, "prefer_fibres": [], "avoid_fibres": [],
            "prefer_structure": None, "gsm_min": None, "gsm_max": None,
            "needs_followup": False, "followup_question": None}
    if rng.random() < 0.12:  # vague request
        q = rng.choice(VAGUE[split])
        if rng.random() < 0.4:
            tr, te, pref, avoid = rng.choice(FIBRE_CLAUSES)
            q += " " + rng.choice((tr, te)[split])
            spec["prefer_fibres"], spec["avoid_fibres"] = sorted(pref), sorted(avoid)
        spec["needs_followup"], spec["followup_question"] = True, FOLLOWUP
        return {"query": q, "spec": spec}
    parts = [rng.choice(OPENERS[split])]
    use = rng.choice(list(END_USE) + ["unspecified"])
    wanted = dict(END_USE_DEFAULTS[use])
    mods = rng.sample(list(MODIFIERS), k=rng.choice([0, 1, 1, 2]) if use != "unspecified" else rng.choice([1, 2]))
    phrase_mods = [rng.choice(MODIFIERS[m][split]) for m in mods]
    for m in mods:
        wanted[m] = 1.0
    structure, struct_phrase = None, ""
    if rng.random() < 0.25:
        tr, te, structure = rng.choice(STRUCTURE_CLAUSES)
        struct_phrase = rng.choice((tr, te)[split])
    # adjectives go before "fabric", relative clauses ("that ...", "with ...") after it
    pre = [p for p in phrase_mods if not p.startswith(("that ", "with "))]
    post = [p for p in phrase_mods if p.startswith(("that ", "with "))]
    noun = " ".join(x for x in (", ".join(pre), struct_phrase, "fabric") if x)
    if post:
        noun += " " + " and ".join(post)
    if use == "unspecified":
        parts.append(("a " if rng.random() < 0.5 else "") + noun)
    else:
        if phrase_mods or structure or rng.random() < 0.5:
            parts.append(noun + " for")
        parts.append(rng.choice(END_USE[use][split]))
    if rng.random() < 0.35:
        tr, te, pref, avoid = rng.choice(FIBRE_CLAUSES)
        parts.append(rng.choice((tr, te)[split]))
        spec["prefer_fibres"], spec["avoid_fibres"] = sorted(pref), sorted(avoid)
    if rng.random() < 0.35:
        phrase, gmin, gmax = _gsm_clause(rng, split, structure)
        parts.append(phrase)
        spec["gsm_min"], spec["gsm_max"] = gmin, gmax
    spec["end_use"] = use
    spec["wanted"] = {k: wanted[k] for k in sorted(wanted)}
    spec["prefer_structure"] = structure
    q = " ".join(p.strip() for p in parts if p.strip())
    if rng.random() < 0.3:
        q = q.lower()
    return {"query": q, "spec": spec}


def build(n_train: int = 800, n_val: int = 100, n_test: int = 200, seed: int = 2026) -> dict[str, list[dict]]:
    rng = random.Random(seed)
    cat = load_catalog()
    out: dict[str, list[dict]] = {"train": [], "val": [], "test": []}
    seen: set[str] = set()
    for name, n, split in (("train", n_train, 0), ("val", n_val, 0), ("test", n_test, 1)):
        while len(out[name]) < n:
            ex = make_example(rng, split)
            if ex["query"].lower() in seen:
                continue
            spec, errs = validate(ex["spec"])
            if errs:  # a generator bug, never silently kept
                raise AssertionError(f"invalid gold spec for {ex['query']!r}: {errs}")
            seen.add(ex["query"].lower())
            ex["spec"] = spec
            ex["gold_fabric"] = None if spec["needs_followup"] else rank(to_match_spec(spec), cat)[0].fabric_id
            ex["id"] = f"{name}-{len(out[name]):04d}"
            out[name].append(ex)
    return out


def write(out_dir: Path = OUT, **kw) -> dict[str, int]:
    data = build(**kw)
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, rows in data.items():
        with open(out_dir / f"{name}.jsonl", "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, sort_keys=True) + "\n")
    (out_dir / "prompt.json").write_text(json.dumps(
        {"system": SYSTEM, "few_shot": [{"query": q, "spec": s} for q, s in FEW_SHOT]}, indent=2), encoding="utf-8")
    return {k: len(v) for k, v in data.items()}


if __name__ == "__main__":
    print(write())
