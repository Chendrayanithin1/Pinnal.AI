"""The fabric-request spec the LLM must produce, and its validator.

This is the contract between the language model and the rest of Pinnal. The LLM's only
job is to turn free text into this JSON. It never produces physics numbers (hard rule 1):
the matcher picks a catalogue fabric, and the physics values come from the parameter
table.

JSON shape:
{
  "end_use": one of END_USES,
  "wanted": {attribute: 0.5 | 1.0, ...},     # attributes from catalog.ATTRIBUTES
  "prefer_fibres": [fibre, ...],              # from FIBRES
  "avoid_fibres": [fibre, ...],
  "prefer_structure": null | one of STRUCTURES,
  "gsm_min": null | number,
  "gsm_max": null | number,
  "needs_followup": bool,                     # true when the request is too vague
  "followup_question": null | string
}

The validator is strict: model output is untrusted. Unknown keys, wrong types, out-of-range
values and impossible combinations (from the brief, e.g. interlock below 150 GSM) make it
invalid, and invalid output never reaches the matcher.
"""

from __future__ import annotations

import json
import re

from ..catalog import ATTRIBUTES, STRUCTURES
from ..match import Spec

END_USES = ("sportswear", "everyday", "fitted_stretch", "loungewear", "base_layer", "uniform", "unspecified")
FIBRES = ("cotton", "elastane", "polyester", "modal")  # modal added 2026-12-16 with the cotton-modal jersey
LEVELS = (0.5, 1.0)
KEYS = ("end_use", "wanted", "prefer_fibres", "avoid_fibres", "prefer_structure", "gsm_min", "gsm_max",
        "needs_followup", "followup_question")
GSM_RANGE = (80.0, 400.0)
INTERLOCK_MIN_GSM = 150.0  # brief, Phase 5: interlock below 150 GSM is not a real fabric


def extract_json(text: str) -> str | None:
    """The first balanced {...} block in a model's raw output (models sometimes add prose or
    ```json fences). No eval and no repair: either it parses as-is or it is invalid."""
    text = re.sub(r"```(?:json)?", "", text)
    start = text.find("{")
    if start < 0:
        return None
    depth, in_str, esc = 0, False, False
    for i in range(start, len(text)):
        ch = text[i]
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
        elif ch == '"':
            in_str = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[start:i + 1]
    return None


def validate(obj) -> tuple[dict | None, list[str]]:
    """Return (normalised spec dict, errors). The spec is None when there are any errors."""
    errs: list[str] = []
    if not isinstance(obj, dict):
        return None, ["not a JSON object"]
    extra = set(obj) - set(KEYS)
    if extra:
        errs.append(f"unknown keys {sorted(extra)}")
    missing = [k for k in KEYS if k not in obj]
    if missing:
        errs.append(f"missing keys {missing}")
        return None, errs
    if obj["end_use"] not in END_USES:
        errs.append(f"end_use must be one of {END_USES}")
    w = obj["wanted"]
    if not isinstance(w, dict) or any(k not in ATTRIBUTES for k in w) or any(v not in LEVELS for v in w.values()):
        errs.append(f"wanted must map attributes {ATTRIBUTES} to 0.5 or 1.0")
    for key in ("prefer_fibres", "avoid_fibres"):
        v = obj[key]
        if not isinstance(v, list) or any(f not in FIBRES for f in v) or len(set(v)) != len(v):
            errs.append(f"{key} must be a list of distinct fibres from {FIBRES}")
    if isinstance(obj["prefer_fibres"], list) and isinstance(obj["avoid_fibres"], list) and \
            set(obj["prefer_fibres"]) & set(obj["avoid_fibres"]):
        errs.append("a fibre cannot be both preferred and avoided")
    if obj["prefer_structure"] is not None and obj["prefer_structure"] not in STRUCTURES:
        errs.append(f"prefer_structure must be null or one of {STRUCTURES}")
    for key in ("gsm_min", "gsm_max"):
        v = obj[key]
        if v is not None and (isinstance(v, bool) or not isinstance(v, (int, float))
                              or not GSM_RANGE[0] <= v <= GSM_RANGE[1]):
            errs.append(f"{key} must be null or a number in {GSM_RANGE}")
    if not errs and obj["gsm_min"] is not None and obj["gsm_max"] is not None and obj["gsm_min"] > obj["gsm_max"]:
        errs.append("gsm_min > gsm_max")
    if not errs and obj["prefer_structure"] == "interlock" and obj["gsm_max"] is not None \
            and obj["gsm_max"] < INTERLOCK_MIN_GSM:
        errs.append(f"interlock below {INTERLOCK_MIN_GSM:.0f} GSM is not possible")
    if not isinstance(obj["needs_followup"], bool):
        errs.append("needs_followup must be true or false")
    q = obj["followup_question"]
    if obj.get("needs_followup") is True and (not isinstance(q, str) or not q.strip() or len(q) > 300):
        errs.append("a follow-up question (1-300 chars) is required when needs_followup is true")
    if obj.get("needs_followup") is False and q is not None:
        errs.append("followup_question must be null when needs_followup is false")
    if errs:
        return None, errs
    spec = {k: obj[k] for k in KEYS}
    spec["wanted"] = {k: float(v) for k, v in sorted(obj["wanted"].items())}
    spec["prefer_fibres"] = sorted(obj["prefer_fibres"])
    spec["avoid_fibres"] = sorted(obj["avoid_fibres"])
    for key in ("gsm_min", "gsm_max"):
        spec[key] = None if obj[key] is None else float(obj[key])
    return spec, []


def parse_model_output(text: str) -> tuple[dict | None, list[str]]:
    """Raw model text -> (valid spec or None, errors)."""
    if not isinstance(text, str) or len(text) > 20_000:
        return None, ["output missing or too long"]
    block = extract_json(text)
    if block is None:
        return None, ["no JSON object found"]
    try:
        obj = json.loads(block)
    except json.JSONDecodeError as e:
        return None, [f"invalid JSON: {e.msg}"]
    return validate(obj)


def to_match_spec(spec: dict) -> Spec:
    return Spec(end_use=spec["end_use"].replace("_", " "), wanted=dict(spec["wanted"]),
                prefer_fibres=list(spec["prefer_fibres"]), avoid_fibres=list(spec["avoid_fibres"]),
                prefer_structure=spec["prefer_structure"], gsm_min=spec["gsm_min"], gsm_max=spec["gsm_max"])
