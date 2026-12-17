"""Build the citation index from corpus/manifest.json (offline; needs Ollama running locally
with nomic-embed-text pulled, or --no-embed for BM25 only).

    .venv\\Scripts\\python.exe scripts\\rag_build.py
    .venv\\Scripts\\python.exe scripts\\rag_build.py --no-embed

Writes corpus/index/chunks.jsonl, embeddings.npy and meta.json. Takes about a minute for
the current corpus on the i5 laptop.
"""

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pinnal.rag.corpus import extract_chunks, load_manifest  # noqa: E402
from pinnal.rag.embed import OllamaEmbedder  # noqa: E402
from pinnal.rag.index import Index  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-embed", action="store_true", help="BM25 only (no Ollama)")
    a = ap.parse_args()
    t0 = time.time()
    manifest = load_manifest()
    chunks = extract_chunks(manifest)
    print(f"{len(manifest)} documents -> {len(chunks)} chunks ({time.time() - t0:.1f} s)")
    if a.no_embed:
        idx = Index(chunks)
    else:
        emb = OllamaEmbedder()
        if not emb.available():
            sys.exit("Ollama or nomic-embed-text not available: run `ollama pull nomic-embed-text`, or use --no-embed")
        idx = Index.build(chunks, emb)
    idx.save()
    print(f"index saved ({time.time() - t0:.1f} s)")


if __name__ == "__main__":
    main()
