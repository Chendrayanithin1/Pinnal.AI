"""Deterministic matcher: fabric request spec -> best catalogue fabric, with reasons.

No LLM is involved here. The LLM only turns free text into a spec; the choice itself is
a transparent weighted score, so the same spec always picks the same fabric and every
point of the score can be explained.

score = sum_a w_a * attr_a / sum_a w_a         (wanted properties, 0-1 each)
      + 0.10 if a preferred fibre is in the blend, - 1.00 per avoided fibre present
        (an explicit "avoid" acts as an exclusion: such a fabric wins only if every
        fabric contains an avoided fibre)
      + 0.05 if the structure is preferred
      - 0.15 if the fabric's GSM is outside the requested range
      + 0.05 per end-use keyword shared with the request (max 0.10)
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .catalog import ATTRIBUTES, Fabric

LABELS = {
    "moisture_wicking": "moves sweat away from the skin",
    "quick_dry": "dries quickly",
    "absorbency": "absorbs moisture",
    "stretch": "stretches and recovers",
    "softness": "feels soft",
    "breathability": "breathes",
    "warmth": "keeps warm",
    "durability": "holds up to wear",
}


@dataclass
class Spec:
    """Mirror of the LLM schema (llm/schema.py) that the matcher needs."""

    end_use: str = ""
    wanted: dict[str, float] = field(default_factory=dict)  # attribute -> importance 0-1
    prefer_fibres: list[str] = field(default_factory=list)
    avoid_fibres: list[str] = field(default_factory=list)
    prefer_structure: str | None = None
    gsm_min: float | None = None
    gsm_max: float | None = None


@dataclass
class Match:
    fabric_id: str
    display_name: str
    score: float
    reasons: list[str]
    breakdown: dict[str, float]


def _score(fab: Fabric, spec: Spec) -> Match:
    wanted = {a: w for a, w in spec.wanted.items() if a in ATTRIBUTES and w > 0}
    total_w = sum(wanted.values())
    base = sum(w * fab.attributes[a] for a, w in wanted.items()) / total_w if total_w else 0.5
    breakdown = {"properties": base}
    reasons = []
    for a, w in sorted(wanted.items(), key=lambda kv: -kv[1] * fab.attributes[kv[0]]):
        v = fab.attributes[a]
        if w >= 0.5 and v >= 0.7:
            reasons.append(f"{LABELS[a]} ({v:.1f}/1)")
        elif w >= 0.5 and v <= 0.4:
            reasons.append(f"weaker: {LABELS[a]} ({v:.1f}/1)")
    fib = {k.lower() for k in fab.fibre}
    bonus = 0.0
    if spec.prefer_fibres and fib & {f.lower() for f in spec.prefer_fibres}:
        bonus += 0.10
        reasons.append(f"contains preferred fibre ({', '.join(sorted(fib & {f.lower() for f in spec.prefer_fibres}))})")
    avoided = fib & {f.lower() for f in spec.avoid_fibres}
    if avoided:
        bonus -= 1.00 * len(avoided)
        reasons.append(f"contains a fibre you wanted to avoid ({', '.join(sorted(avoided))})")
    if spec.prefer_structure and spec.prefer_structure == fab.structure:
        bonus += 0.05
        reasons.append(f"{fab.structure.replace('_', ' ')} structure, as requested")
    if (spec.gsm_min is not None and fab.gsm < spec.gsm_min) or (spec.gsm_max is not None and fab.gsm > spec.gsm_max):
        bonus -= 0.15
        reasons.append(f"{fab.gsm:.0f} GSM is outside the requested range")
    words = set(spec.end_use.lower().replace("-", " ").split())
    shared = [u for u in fab.end_uses if set(u.lower().replace("-", " ").split()) & words]
    if shared:
        bonus += min(0.10, 0.05 * len(shared))
        reasons.append(f"typical use: {', '.join(shared[:2])}")
    breakdown["adjustments"] = bonus
    return Match(fab.id, fab.display_name, base + bonus, reasons, breakdown)


def rank(spec: Spec, fabrics: dict[str, Fabric]) -> list[Match]:
    """All fabrics, best first. Ties break on fabric id so the order is deterministic."""
    return sorted((_score(f, spec) for f in fabrics.values()), key=lambda m: (-m.score, m.fabric_id))
