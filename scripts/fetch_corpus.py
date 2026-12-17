"""Download the citation corpus listed in corpus/manifest.json (the PDFs are not in git).

    .venv\\Scripts\\python.exe scripts\\fetch_corpus.py

Each file is fetched from its manifest URL and kept only if its sha256 matches the
manifest, so a changed or substituted paper is rejected instead of silently indexed.
Some publishers block automated downloads; the script then names the file to save by
hand from the URL. Afterwards build the index: scripts\\rag_build.py.
"""

import hashlib
import json
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CORPUS = ROOT / "corpus"
MAX_BYTES = 30 * 1024 * 1024
UA = "Mozilla/5.0 (pinnal corpus fetch)"


def main() -> int:
    docs = json.loads((CORPUS / "manifest.json").read_text(encoding="utf-8"))["documents"]
    missing = 0
    for d in docs:
        dest = (CORPUS / d["file"]).resolve()
        if CORPUS.resolve() not in dest.parents:
            print(f"{d['id']}: path escapes corpus/, skipped")
            missing += 1
            continue
        if dest.exists() and hashlib.sha256(dest.read_bytes()).hexdigest() == d["sha256"]:
            print(f"{d['id']}: present")
            continue
        try:
            req = urllib.request.Request(d["url"], headers={"User-Agent": UA})
            with urllib.request.urlopen(req, timeout=60) as r:  # noqa: S310 (URLs are from the reviewed manifest)
                data = r.read(MAX_BYTES + 1)
        except OSError as e:
            print(f"{d['id']}: download failed ({e}); save it by hand from {d['url']} as {d['file']}")
            missing += 1
            continue
        if len(data) > MAX_BYTES or hashlib.sha256(data).hexdigest() != d["sha256"]:
            print(f"{d['id']}: got a different file than the manifest pins (blocked page or new version); "
                  f"save it by hand from {d['url']} and check it")
            missing += 1
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(data)
        print(f"{d['id']}: downloaded")
    print(f"{len(docs) - missing}/{len(docs)} documents ready")
    return 1 if missing else 0


if __name__ == "__main__":
    sys.exit(main())
