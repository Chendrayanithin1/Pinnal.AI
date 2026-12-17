"""Propose passages for a fabric's parameters, for a person to turn into citation rows.

    .venv\\Scripts\\python.exe scripts\\rag_suggest.py cotton_elastane_200
    .venv\\Scripts\\python.exe scripts\\rag_suggest.py --query "load at 10% strain wale direction rib"

For each parameter it builds a query from the fabric and parameter name, searches the
index, and prints the top chunks with their ids. It never writes citations.csv. A
person picks a passage, copies the quote and number, states the factor, and
verify.check() decides whether the row stands.
"""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pinnal.catalog import load_catalog, parameter_provenance  # noqa: E402
from pinnal.rag.embed import OllamaEmbedder  # noqa: E402
from pinnal.rag.index import Index  # noqa: E402

QUERY_HINT = {
    "areal_density": "mass per unit area g/m2 fabric weight",
    "shear": "shear rigidity G gf/cm degree knitted fabric",
    "bending_wale": "bending rigidity B wale direction knitted fabric",
    "bending_course": "bending rigidity B course direction knitted fabric",
    "wick_D0_wale": "wicking rate wale direction capillary diffusion coefficient",
    "wick_D0_course": "wicking rate course direction capillary diffusion coefficient",
    "water_capacity": "water absorbed at saturation sorption ability g",
}


def query_for(fab, name: str) -> str:
    if name.startswith("tension_"):
        d, strain = name[len("tension_"):].split("@")
        hint = f"load N at {float(strain) * 100:.0f}% strain {d} direction"
    else:
        hint = QUERY_HINT.get(name, name.replace("_", " "))
    return f"{fab.structure.replace('_', ' ')} {' '.join(fab.fibre)} {hint}"


def show(idx: Index, q: str, k: int) -> None:
    hits, mode = idx.search(q, k)
    print(f"\n### {q}   [{mode}]")
    for h in hits:
        print(f"--- {h.chunk.id} (page {h.chunk.page}, rrf {h.score:.4f}, bm25 #{h.bm25_rank}, dense #{h.dense_rank})")
        print(h.chunk.text[:600])


def main():
    sys.stdout.reconfigure(encoding="utf-8")  # passages hold Turkish letters etc.; the Windows console code page would crash
    ap = argparse.ArgumentParser()
    ap.add_argument("fabric", nargs="?")
    ap.add_argument("--query")
    ap.add_argument("-k", type=int, default=3)
    a = ap.parse_args()
    idx = Index.load(embedder=OllamaEmbedder())
    if a.query:
        show(idx, a.query, a.k)
        return
    fab = load_catalog()[a.fabric]
    for row in parameter_provenance(fab):
        print(f"\n======== {fab.id}.{row['name']} = {row['value']:g} {row['unit']} ({row['status']})")
        show(idx, query_for(fab, row["name"]), a.k)


if __name__ == "__main__":
    main()
