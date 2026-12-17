"""The citation gate. A citation supports a parameter value only if all of these hold:

1. The quote occurs in the cited chunk (whitespace-normalised, case-sensitive). So the
   quote is real text from the document, not a paraphrase.
2. The quoted number occurs in the quote as a whole number token (so "5.11" does not
   match inside "15.11"). So the number is really in the passage.
3. number x factor equals the parameter value to within 0.5 %. The factor is the unit
   conversion or derivation, stated in words in the row, so "derived" values show
   their arithmetic. 0.5 % allows for rounding the converted value, nothing more.

Decimal commas (European tables print "12,19") are accepted only when the row says so
(decimal_comma = yes), because "134,540" is a thousands separator in the same paper.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

REL_TOL = 5e-3


@dataclass(frozen=True)
class Check:
    ok: bool
    reason: str


def norm_ws(s: str) -> str:
    return " ".join(s.split())


def parse_number(token: str, decimal_comma: bool) -> float:
    t = token.replace(" ", "")
    if decimal_comma:
        if "." in t:
            raise ValueError(f"{token!r}: decimal_comma set but the number has a '.'")
        t = t.replace(",", ".")
    elif "," in t:
        raise ValueError(f"{token!r}: has a comma; set decimal_comma if it is a decimal mark")
    return float(t)


def number_in(token: str, text: str) -> bool:
    """Whole-token match: not preceded or followed by a digit, '.' or ',' that would make it
    part of a longer number."""
    return re.search(rf"(?<![\d.,]){re.escape(token)}(?![\d]|[.,]\d)", text) is not None


def check(chunk_text: str, quote: str, quoted_number: str, factor: float, value: float,
          decimal_comma: bool = False) -> Check:
    if not quote.strip():
        return Check(False, "empty quote")
    if norm_ws(quote) not in norm_ws(chunk_text):
        return Check(False, "quote is not in the cited passage")
    if not number_in(quoted_number, quote):
        return Check(False, f"number {quoted_number} is not in the quote")
    try:
        n = parse_number(quoted_number, decimal_comma)
    except ValueError as e:
        return Check(False, str(e))
    got = n * factor
    if value == 0 or abs(got - value) > REL_TOL * abs(value):
        return Check(False, f"{quoted_number} x {factor:g} = {got:.6g}, but the parameter is {value:.6g}")
    return Check(True, "ok")
