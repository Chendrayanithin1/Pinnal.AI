"""params/citations.csv -> verified citations, joined to a fabric's parameter rows.

Columns:
  fabric_id, name      the parameter, named as parameter_provenance() names it
                       (e.g. "shear", "tension_course@0.10")
  doc_id, chunk_id     where the passage is (chunk ids come from rag_suggest.py output)
  quote                exact text copied from the chunk, a table row or a sentence
  quoted_number        the number exactly as printed in the quote
  decimal_comma        "yes" if the paper prints decimal commas
  factor               quoted_number x factor = parameter value (1 if same unit)
  derivation           in words: what the factor is and why (shown in the UI)

A row that fails verify.check() is reported and never shown as evidence.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

from .corpus import CHUNKS, MANIFEST, Chunk, load_chunks, load_manifest
from .verify import check

ROOT = Path(__file__).resolve().parents[3]
CITATIONS = ROOT / "params" / "citations.csv"
COLUMNS = ("fabric_id", "name", "doc_id", "chunk_id", "quote", "quoted_number", "decimal_comma", "factor",
           "derivation")


@dataclass(frozen=True)
class Citation:
    fabric_id: str
    name: str
    doc_id: str
    chunk_id: str
    page: int
    quote: str
    quoted_number: str
    factor: float
    derivation: str
    passage: str
    document: dict  # title, authors, year, venue, doi, url, licence


def load_rows(path: Path = CITATIONS) -> list[dict]:
    if not Path(path).exists():
        return []
    with open(path, newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    for r in rows:
        missing = [c for c in COLUMNS if c not in r]
        if missing:
            raise ValueError(f"citations.csv is missing columns {missing}")
    return rows


def resolve(rows: list[dict], values: dict[tuple[str, str], float], chunks: dict[str, Chunk],
            manifest: dict[str, dict]) -> tuple[dict[tuple[str, str], Citation], list[str]]:
    """Verify each row. Returns the verified citations keyed by (fabric_id, name), and an
    error line for every row that failed."""
    good: dict[tuple[str, str], Citation] = {}
    errors: list[str] = []
    for i, r in enumerate(rows, start=2):  # line 1 is the header
        where = f"citations.csv line {i} ({r['fabric_id']}.{r['name']})"
        key = (r["fabric_id"], r["name"])
        if key not in values:
            errors.append(f"{where}: no such parameter")
            continue
        if r["doc_id"] not in manifest:
            errors.append(f"{where}: unknown document {r['doc_id']}")
            continue
        c = chunks.get(r["chunk_id"])
        if c is None or c.doc_id != r["doc_id"]:
            errors.append(f"{where}: chunk {r['chunk_id']} not in the index for {r['doc_id']}")
            continue
        try:
            factor = float(r["factor"])
        except ValueError:
            errors.append(f"{where}: factor is not a number")
            continue
        res = check(c.text, r["quote"], r["quoted_number"].strip(), factor, values[key],
                    decimal_comma=r["decimal_comma"].strip().lower() == "yes")
        if not res.ok:
            errors.append(f"{where}: {res.reason}")
            continue
        if key in good:
            errors.append(f"{where}: duplicate citation for this parameter")
            continue
        d = manifest[r["doc_id"]]
        good[key] = Citation(r["fabric_id"], r["name"], r["doc_id"], c.id, c.page, r["quote"],
                             r["quoted_number"].strip(), factor, r["derivation"], c.text,
                             {k: d.get(k) for k in ("title", "authors", "year", "venue", "doi", "url", "licence")})
    return good, errors


def load_verified(param_values: dict[tuple[str, str], float], path: Path = CITATIONS,
                  chunks_path: Path = CHUNKS, manifest_path: Path = MANIFEST):
    chunks = {c.id: c for c in load_chunks(chunks_path)}
    return resolve(load_rows(path), param_values, chunks, load_manifest(manifest_path))
