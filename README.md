# Pinnal AI (V0)

Pinnal is a physics-based tool that predicts how a knitted fabric drapes, stretches and handles sweat, starting from its specification. Think of it as "Cursor for fabric engineering". You type a plain-language request such as *"breathable stretchy tee for running"*. A local language model turns it into a validated spec. A transparent scorer then picks the closest fabric from the catalogue, and the app shows that fabric's simulated drape, stretch curve and wicking.

Every number on screen comes from a solver run or a parameter table that labels its source (measured, literature, derived or assumed). **The language model never produces physics numbers.** It only turns words into a spec.

V0 is a capstone demo that runs fully offline on a laptop. Calibration against real swatches from Tiruppur knit mills comes later. See [docs/V0_BRIEF.md](docs/V0_BRIEF.md) for the brief and [NOTES.md](NOTES.md) for every decision, parameter source and result.

## What's in it

| Part | Where | What it does |
|---|---|---|
| Cloth solver | `src/pinnal/cloth/` | Triangle-mesh cloth in [NVIDIA Warp](https://github.com/NVIDIA/warp), with semi-implicit Euler and XPBD integrators. It has an orthotropic membrane with Poisson contraction, bending, collision and energy checks. |
| Virtual tests | `src/pinnal/virtual_tests/` | Software versions of the lab tests: Cusick drape (ISO 9073-9), strip stretch (EN 14704-1) and cantilever bending (ASTM D1388, checked against the elastica). |
| Water | `src/pinnal/water/` | Horizontal wicking, like an AATCC 198-style drop spread, checked against analytic solutions. |
| Catalogue and matcher | `catalog/`, `params/`, `src/pinnal/catalog.py`, `match.py` | 9 knit fabrics and their parameter tables. A deterministic scorer explains its reasons for every ranking. |
| LLM front end | `src/pinnal/llm/` | Turns a request into a spec using Qwen2.5-3B via Ollama, behind a swappable provider and a strict validator. It also holds the dataset and harness used to compare the base model, few-shot prompting and LoRA. |
| Citation retrieval | `src/pinnal/rag/`, `corpus/` | Offline hybrid search (BM25 plus nomic-embed-text, fused by reciprocal rank fusion) over open-access papers. A verifier accepts a citation only if the quoted number is in the passage and matches the parameter value. |
| API | `src/pinnal/api/` | A FastAPI app that serves the catalogue, the precomputed results and parameters with their citations, and runs query → spec → match. |
| Web app | `web/` | A React and three.js workbench with a copilot, a fabric explorer, a 3D drape view, stretch and wicking charts, and a Sources tab. |

## Catalogue

| Fabric | Structure | GSM | Drape coefficient (simulated) |
|---|---|---|---|
| 100% cotton jersey | single jersey | 180 | 0.342 ± 0.004 |
| Cotton-elastane jersey | single jersey | 200 | 0.338 ± 0.009 |
| Polyester interlock | interlock | 170 | 0.492 ± 0.006 |
| 95/5 cotton-elastane 1x1 rib | rib | 220 | 0.321 ± 0.004 |
| Cotton pique | pique | 200 | 0.418 ± 0.004 |
| 60/40 cotton-polyester fleece | fleece | 300 | 0.500 ± 0.018 |
| 95/5 cotton-elastane French terry | French terry | 340 | 0.420 ± 0.005 |
| 50/50 cotton-modal jersey | single jersey | 160 | 0.297 ± 0.004 |
| 90/10 polyester-elastane jersey | single jersey | 180 | 0.292 ± 0.005 |

Drape values are the mean ± SD over 5 seeded runs. Most material parameters are still **assumed**, and the app labels them that way. Stretch points for the rib, the French terry and the cotton-elastane jersey are cited from Idris et al. 2024 (JFBI) and pass the verifier. See `params/citations.csv`.

## Setup (Windows, Python 3.11)

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
cd web; npm ci; cd ..
```

For the copilot and the embedding side of citation search, install [Ollama](https://ollama.com) and pull the two models:

```powershell
ollama pull qwen2.5:3b
ollama pull nomic-embed-text
```

On laptops whose GPU lacks 16-bit storage (for example a GeForce MX250), Ollama's Vulkan backend crashes on every model load. Set `OLLAMA_VULKAN=0` and restart Ollama to run on the CPU instead. Without Ollama the app still works: the copilot is unavailable, and citation search falls back to BM25.

## Run the demo

Start the API in one terminal:

```powershell
$env:PYTHONPATH = "src"; .\.venv\Scripts\python.exe -m uvicorn pinnal.api.app:app --port 8000
```

Start the web app in another:

```powershell
cd web; npm run dev
```

Open http://127.0.0.1:5173. The app shows results precomputed offline with the same solver, because one drape takes several minutes on a laptop CPU.

## Tests

```powershell
.\.venv\Scripts\python.exe -m pytest -m "not slow"
```

The `slow` marker covers the long acceptance runs, such as drape convergence.

## Recomputing results

These runs are slow (about 30–60 min per fabric on an i5-8265U), so run them one at a time:

```powershell
.\.venv\Scripts\python.exe scripts\precompute_demo.py cotton_pique_200
```

```powershell
.\.venv\Scripts\python.exe scripts\precompute_demo.py --wicking-only
```

```powershell
.\.venv\Scripts\python.exe scripts\phase2\run_virtual_test.py configs\phase2\stretch_wale.json
```

Phase 1 solver checks (energy, convergence, timestep) live in `scripts/phase1/`, and their outputs are in `results/phase1/`.

## Citation corpus

The papers are open access, but their licences haven't been verified, so the PDFs are **not** in git. `corpus/manifest.json` pins each one by URL and sha256. `corpus/index/` holds the built index, including the text extracted from the papers, because the API reads it at startup.

To get the PDFs and rebuild the index:

```powershell
.\.venv\Scripts\python.exe scripts\fetch_corpus.py
```

```powershell
.\.venv\Scripts\python.exe scripts\rag_build.py
```

The fetch script rejects any file whose hash doesn't match the manifest. Some publishers block automated downloads; in that case the script tells you which file to save by hand.

To find passages for a fabric's parameters, or for any question:

```powershell
.\.venv\Scripts\python.exe scripts\rag_suggest.py cotton_elastane_rib_220
```

```powershell
.\.venv\Scripts\python.exe scripts\rag_suggest.py --query "loop tensile load at 15% extension"
```

Retrieval only proposes passages. A person writes the row in `params/citations.csv`, and the verifier checks it every time the app starts.

## LLM evaluation (capstone)

`data/llm/` holds the query → spec dataset: 800 training, 100 validation and 200 test examples, generated by rules with no LLM labelling. `notebooks/capstone_lora_eval.ipynb` runs the base model, few-shot prompting and LoRA on Colab. `src/pinnal/llm/evaluate.py` scores all three locally with the same validator and matcher.

To bundle the files for Colab, run `scripts/pack_colab_eval.py`.

## Limitations (V0)

- Most material parameters are assumed until swatches are measured. The Sources tab shows each parameter's status.
- The matcher picks from the pre-simulated catalogue. It doesn't simulate new fabrics live.
- The simulated drape coefficients haven't yet been checked against physical Cusick tests.

## Project rules

[CLAUDE.md](CLAUDE.md) sets how AI assistants work in this repo, including security review before commits and the UI design rules. [PRODUCT.md](PRODUCT.md) describes the users and the product.
