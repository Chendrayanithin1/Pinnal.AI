# Product

<!-- impeccable:product-schema 1 -->

## Platform

web

## Stack

React + three.js single-page app (Vite), talking to a local Python API (FastAPI) that serves precomputed simulation results and runs the local LLM (Ollama, Qwen2.5-3B). Chosen by the owner on 2026-12-13.

## Users

- **Capstone examiners (V0 demo):** watching on a projector while the owner drives the app live on his laptop. They judge whether the system is technically sound and honest about what it does.
- **Tiruppur knit-mill and garment people:** the real future users. Their job is to choose or specify a knitted fabric for a garment ("sweat-resistant sportswear") without sampling many physical swatches.

## Product Purpose

Pinnal predicts how a knitted fabric drapes, stretches and handles sweat from its specification, using physics simulation calibrated, in time, against real swatches from Tiruppur mills. In V0 a plain-language request is turned into a validated spec, matched to the closest of three pre-simulated fabrics, and shown with its simulated drape, stretch curve and wicking behaviour. Success for the demo is that the panel follows the chain from request to physics and trusts it because every number's origin is visible.

## Positioning

The language model never produces physics numbers. It only turns words into a validated spec. The fabric choice is a transparent, deterministic score, and every simulated result traces to a solver run, with every parameter labelled with its source and status (measured, literature, assumed, derived). Results come from verified physics (drape convergence, exact checks of the stretch and cantilever tests, wicking checks against analytic solutions), not from a generative model's guess.

## Operating Context

- Demo: an offline laptop (i5-8265U, 8 GB RAM) driven by the owner on a projector. Text and 3D must read at room distance, and nothing may depend on the internet.
- Simulations are too slow to run live on this laptop (about 4 min per drape), so V0 shows results precomputed offline with the same solver. The UI states this plainly ("matched to closest pre-simulated fabric").
- Industry tests the virtual results mirror: Cusick drape (ISO 9073-9), strip stretch (EN 14704-1), cantilever bending (ASTM D1388), horizontal wicking (AATCC 198-style drop spread).

## Capabilities and Constraints

- V0 catalogue: three fabrics (cotton single jersey 180 GSM, cotton-elastane jersey 200 GSM, polyester interlock 170 GSM).
- Most physics parameters are currently `assumed` (placeholders within literature ranges), pending calibration against measured swatches. The UI must show this, not hide it.
- Results per fabric: drape coefficient (mean ± SD over 5 runs) with fold count, a 3D drape mesh (glTF), force-extension curves along the wale and course, and a wicking spread animation with wetted area over time.
- LLM output can be invalid or vague. The app must handle the follow-up question case and the invalid-output case gracefully.
- Undecided: how live simulation would work in production (it would need a server or GPU).

## Brand Commitments

- Name: **Pinnal**, from Tamil பின்னல் ("braid, plait, knit"). This ties to Tiruppur's knitwear industry and can inform the voice. There's no logo, palette or tagline yet.

## Evidence on Hand

- Solver verification results in `results/phase1/` and `results/phase2/` (convergence, energy, stretch and cantilever checks), described in NOTES.md.
- Query → spec evaluation (base vs few-shot vs LoRA) in progress. Do not show numbers until `results/llm/eval_report.json` exists.
- No customer testimonials, mill partnerships, measured swatch data or benchmarks exist yet. Never fabricate any.

## Product Principles

1. **Show the chain.** Request → spec → match → physics → result, each step visible and inspectable.
2. **Honesty over polish.** Assumed values, precomputed results and model limitations are stated where they appear, in plain words.
3. **Physics, not guesswork.** Numbers come from the solver and the parameter table, never from the LLM.
4. **Speak the mill's language.** Use GSM, wale/course, drape coefficient and the standard test names; explain them briefly for non-specialists.

## Accessibility & Inclusion

Projector viewing at room distance: large type, strong contrast, no meaning carried by colour alone, especially wale vs course and fabric comparisons.
