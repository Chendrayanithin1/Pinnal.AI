"""Corpus ingest: manifest-listed PDFs -> page-bounded text chunks.

Why page-bounded: a citation names a page, and a chunk that spans two pages could not be
cited to one. Why line windows rather than sentences: the numbers we cite sit in tables,
and pypdf emits one table row per line, so whole lines keep a row's label and its values
together.

Every file must match the sha256 in the manifest. A swapped or tampered PDF is refused
rather than silently indexed (supply-chain rule: the corpus is an input like a dependency).
"""

from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from dataclasses import asdict, dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
CORPUS = ROOT / "corpus"
MANIFEST = CORPUS / "manifest.json"
INDEX_DIR = CORPUS / "index"
CHUNKS = INDEX_DIR / "chunks.jsonl"

MAX_PDF_BYTES = 30 * 1024 * 1024  # resource cap: a corpus PDF is a paper, not a book
MAX_PAGES = 200
TARGET_CHARS = 700  # ~150-200 tokens: small enough that a hit is specific, big enough for a table row + header
OVERLAP_LINES = 2
_CTRL = re.compile(r"[\x00-\x08\x0b-\x1f\x7f]")


@dataclass(frozen=True)
class Chunk:
    id: str  # "<doc_id>:p<page>:c<n>"
    doc_id: str
    page: int  # 1-based, as printed by a PDF viewer
    text: str


def load_manifest(path: Path = MANIFEST) -> dict[str, dict]:
    docs = json.loads(Path(path).read_text(encoding="utf-8"))["documents"]
    out = {}
    for d in docs:
        if not re.fullmatch(r"[a-z0-9_]+", d["id"]):
            raise ValueError(f"bad doc id {d['id']!r}")
        if d["id"] in out:
            raise ValueError(f"duplicate doc id {d['id']}")
        out[d["id"]] = d
    return out


def clean(text: str) -> str:
    """NFKC folds ligatures (the 'fi' glyph) and full-width digits into plain characters,
    so search and number matching see what a reader sees. Control characters go."""
    text = unicodedata.normalize("NFKC", text)
    return _CTRL.sub("", text)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 16), b""):
            h.update(block)
    return h.hexdigest()


def chunk_page(doc_id: str, page: int, text: str) -> list[Chunk]:
    lines = [ln.strip() for ln in clean(text).splitlines() if ln.strip()]
    chunks, start, n = [], 0, 0
    while start < len(lines):
        end, size = start, 0
        while end < len(lines) and (size < TARGET_CHARS or end == start):
            size += len(lines[end]) + 1
            end += 1
        chunks.append(Chunk(f"{doc_id}:p{page}:c{n}", doc_id, page, "\n".join(lines[start:end])))
        n += 1
        if end >= len(lines):
            break
        start = max(end - OVERLAP_LINES, start + 1)
    return chunks


def extract_chunks(manifest: dict[str, dict], corpus_dir: Path = CORPUS) -> list[Chunk]:
    from pypdf import PdfReader  # imported here so the API can load chunks without pypdf

    out: list[Chunk] = []
    root = corpus_dir.resolve()
    for doc_id, d in manifest.items():
        path = (corpus_dir / d["file"]).resolve()
        if root not in path.parents:
            raise ValueError(f"{doc_id}: file path escapes the corpus folder")
        if path.stat().st_size > MAX_PDF_BYTES:
            raise ValueError(f"{doc_id}: larger than {MAX_PDF_BYTES} bytes")
        if sha256(path) != d["sha256"]:
            raise ValueError(f"{doc_id}: sha256 does not match the manifest (file changed?)")
        reader = PdfReader(str(path))
        if len(reader.pages) > MAX_PAGES:
            raise ValueError(f"{doc_id}: more than {MAX_PAGES} pages")
        for i, pg in enumerate(reader.pages):
            out.extend(chunk_page(doc_id, i + 1, pg.extract_text() or ""))
    return out


def save_chunks(chunks: list[Chunk], path: Path = CHUNKS) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        for c in chunks:
            fh.write(json.dumps(asdict(c), ensure_ascii=False) + "\n")


def load_chunks(path: Path = CHUNKS) -> list[Chunk]:
    if not Path(path).exists():
        return []
    with open(path, encoding="utf-8") as fh:
        return [Chunk(**json.loads(ln)) for ln in fh if ln.strip()]
