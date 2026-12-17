"""Pack what the Colab notebook needs to score predictions with Pinnal's own evaluator.

Writes dist/pinnal_eval.zip with src/pinnal (Python files only), catalog/ and params/, keeping
the repo layout because pinnal.catalog finds its data files relative to the package.
Upload the zip in the notebook's last section. Rebuild it after changing the scorer or catalog.

Usage: python scripts/pack_colab_eval.py
"""

import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "dist" / "pinnal_eval.zip"


def main():
    files = sorted(ROOT.glob("src/pinnal/**/*.py")) + sorted(ROOT.glob("catalog/*.json")) + sorted(ROOT.glob("params/*.csv"))
    OUT.parent.mkdir(exist_ok=True)
    with zipfile.ZipFile(OUT, "w", zipfile.ZIP_DEFLATED) as z:
        for f in files:
            z.write(f, f.relative_to(ROOT).as_posix())
    print(f"wrote {OUT} ({len(files)} files)")


if __name__ == "__main__":
    main()
