"""Prompt for query -> spec. The same text is used by the local Ollama provider, the Colab
evaluation (exported to data/llm/prompt.json) and LoRA training, so all arms see an
identical instruction."""

from __future__ import annotations

import json

from ..catalog import ATTRIBUTES, STRUCTURES
from .spec_format import END_USES, FIBRES

SYSTEM = f"""You convert a customer's fabric request into a JSON spec for a knitted-fabric catalogue.
Reply with ONE JSON object and nothing else. Never invent numbers about fabric physics.

Keys (all required):
- "end_use": one of {list(END_USES)}. Use "unspecified" if the request gives no use.
- "wanted": object mapping properties from {list(ATTRIBUTES)} to 1.0 (essential) or 0.5 (nice to have). Include only properties the request implies.
- "prefer_fibres": list from {list(FIBRES)} the customer asks for; [] if none.
- "avoid_fibres": list from {list(FIBRES)} the customer rules out; [] if none. "natural fibres only" rules out polyester and elastane.
- "prefer_structure": one of {list(STRUCTURES)} if named, else null.
- "gsm_min", "gsm_max": numbers if the weight is given ("180 GSM" -> 170 and 190; "lightweight" -> null and 160; "heavyweight" -> 220 and null), else null.
- "needs_followup": true only if the request has no end use and no wanted property, else false.
- "followup_question": one short question if needs_followup is true, else null.

Guidance for end uses: sportswear -> moisture_wicking 1.0, quick_dry 1.0, stretch 0.5, breathability 0.5; everyday -> breathability 1.0, softness 0.5, absorbency 0.5; fitted_stretch -> stretch 1.0, softness 0.5; loungewear -> softness 1.0, breathability 0.5; base_layer -> warmth 1.0, moisture_wicking 0.5; uniform -> durability 1.0, quick_dry 0.5. Properties the customer states explicitly are 1.0."""

FEW_SHOT = [
    ("Need a sweat-wicking fabric for gym t-shirts, no cotton please",
     {"end_use": "sportswear", "wanted": {"breathability": 0.5, "moisture_wicking": 1.0, "quick_dry": 1.0,
                                          "stretch": 0.5},
      "prefer_fibres": [], "avoid_fibres": ["cotton"], "prefer_structure": None, "gsm_min": None, "gsm_max": None,
      "needs_followup": False, "followup_question": None}),
    ("soft 200 gsm cotton jersey for pyjamas",
     {"end_use": "loungewear", "wanted": {"breathability": 0.5, "softness": 1.0},
      "prefer_fibres": ["cotton"], "avoid_fibres": [], "prefer_structure": "single_jersey", "gsm_min": 190.0,
      "gsm_max": 210.0, "needs_followup": False, "followup_question": None}),
    ("We're starting a clothing brand, what fabric should we use?",
     {"end_use": "unspecified", "wanted": {}, "prefer_fibres": [], "avoid_fibres": [], "prefer_structure": None,
      "gsm_min": None, "gsm_max": None, "needs_followup": True,
      "followup_question": "What will the garment be used for, and what should the fabric feel or perform like?"}),
]


def messages(query: str, few_shot: bool = False) -> list[dict]:
    """Chat messages for one query (system, optional worked examples, user)."""
    msgs = [{"role": "system", "content": SYSTEM}]
    if few_shot:
        for q, spec in FEW_SHOT:
            msgs.append({"role": "user", "content": q})
            msgs.append({"role": "assistant", "content": json.dumps(spec, sort_keys=True)})
    msgs.append({"role": "user", "content": query[:1000]})  # length cap on untrusted input
    return msgs
