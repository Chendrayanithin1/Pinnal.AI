# Pinnal V0: running notes

Decisions, open questions and parameter sources, newest first within each section. See [docs/V0_BRIEF.md](docs/V0_BRIEF.md) for the brief.

## Status

| Phase | State |
|---|---|
| 1 Cloth solver | done, committed (see "Phase 1 results") |
| 2 Virtual tests (Cusick, stretch, cantilever) | done; Poisson membrane model added 2026-12-16 |
| 2b Water tests (wicking) | done |
| Capstone app (API, web, LLM, catalogue of 9, citations) | demo-ready; precomputed results for all 9 fabrics (2026-12-17) |
| Calibration against real swatches | not started |

## Decisions

### Phase 1, A2 reference solver (owner decision, 2026-12-10)

- **A2 must-pass is semi-implicit Euler with dihedral bending.** It is a plain explicit integrator, so it converges to the actual model. XPBD is the fast solver: its drape coefficient at 90×90 must stay within **3%** of the reference (`XPBD_VS_REFERENCE_TOL`).
- **Why XPBD needed this.** XPBD does one Gauss-Seidel sweep per substep, so it doesn't fully solve the stiff stretch constraints, and finer meshes need more sweeps to carry load across the sheet. At 10 substeps per 2 ms frame, DC drifted 0.374 → 0.329 → 0.284 (30/60/90), while semi-implicit Euler gave 0.387 → 0.333 → 0.333.
  - Two diagnostics confirmed the cause. With 10× softer tensile stiffness XPBD nearly converged (0.257, 0.237, 0.232). With 8× stiffer bending it still drifted (0.741, 0.681, 0.637), so the cause is constraint convergence, not unresolved bending length.
  - DC at n=90 against substeps per frame: 10 → 0.284, 20 → 0.317, 40 → 0.324, 80 → 0.330 (reference 0.333).
  - At n=60 more substeps moved XPBD to a *different fold pattern* (0.329 → 0.346 → 0.353), so DC between solvers varies by about ±0.02 by fold pattern. That is why the tolerance is 3% at a single resolution rather than a convergence criterion.
- **XPBD settings.** Drape uses 40 substeps (h_s = 0.05 ms). The A1 energy runs use 20 (h_s = 0.1 ms). At 10 substeps both A1 XPBD criteria failed: damped XPBD rose 4.9×10⁻⁵ between samples, and undamped XPBD rose 1.6% above E₀. At 20 substeps they pass, with the thresholds unchanged.
- **XPBD's limit is accuracy, not stability.** It stays bounded at every step size up to 1/60 s, but in the bulk of the sheet its strain overshoots the semi-implicit reference by:
  - 1.04× at 0.05 ms and 1.22× at 0.1 ms, at 30×30
  - 1.72× at 0.05 ms and 3.06× at 0.1 ms, at 90×90
  - up to 45× at 1 ms

  So XPBD needs smaller steps as the mesh gets finer.
- **Pinned corners are excluded from the strain metric.** The hanging sheet carries its weight on two pinned nodes, which is a point load. The strain there is singular and grows with refinement for any correct solver (about 4% at h = 10 mm, about 12% at h = 3.4 mm), so the accuracy metric skips springs within 3 grid rings of a pin.

### Phase 1 (2026-12-06)

- **Compute.** Warp 1.20 runs on its CPU backend. The MX250's driver (419.72, CUDA 10.1) is too old for Warp's CUDA path. All kernels are float64, because the settle check (|v| < 1e-4 m/s on a 0.3 m sheet) is too close to float32 rounding. `src/pinnal/device.py` is the only place that picks the device; set `PINNAL_DEVICE=cuda:0` once the driver is updated.
- **Frame.** x = course, y = wale, z = up. "Wale bending" means curvature along y, so its fold lines run parallel to x.
- **Continuum inputs only.** The solver takes ρ_A (kg/m²), K_wale and K_course (N/m), G (N/m), and B_wale and B_course (N·m). `material.py` derives per-element constants for any grid spacing h; derivations are in that file's docstring. The tests check that tension, shear, bending and mass don't change with resolution:
  - **Structural springs:** k = (K − G)·w/h. The diagonal shear springs add exactly G to uniaxial tensile stiffness, so G is subtracted (this requires K > G).
  - **Shear springs:** k = G.
  - **Dihedral hinges:** k_e = B·|e|²/(A₁+A₂), with E = ½k_e θ². On this triangulation the coefficient is exactly 1. The test rolls the sheet into a cylinder and gets ½Bκ²·area to within 0.2% at n = 11, 21 and 41.
  - **Skip-one springs:** k = c·B·w/h³ with c = 1 (assumed). These have **no linear bending stiffness** near flat, because the chord shortens as θ². No consistent mapping to B exists; they're kept only because the brief asks for them, and for comparison.
- **Triangulation.** The cell diagonal alternates with (i + j) parity, so the mesh has no global directional bias.
- **Semi-implicit Euler.** Symplectic. Stability estimate: dt < 2/ω_max, with ω_max² ≤ 2·max_i(Σk)/m_i from the Gershgorin bound. The Phase 1 plan wrote a factor of 4; 2 is correct, and is tight for a 1D chain.
- **XPBD.** Small steps with one iteration each: 40 substeps per 2 ms frame for drape and 20 for the energy runs. It started at 10, which was superseded on 2026-12-10; see the decision above. Compliance is α = 1/k. Constraint damping is γ = c/(k·h_s), which uses the same dashpot c as the springs. Constraints get a deterministic greedy graph colouring, so the solve is parallel Gauss-Seidel without atomics. At 90×90 that is 8 spring colours and 21 hinge colours.
- **Contacts.** Position projection with Coulomb friction. The disc is a solid cylinder, so the distance to its closest point automatically rounds the rim. Self-collision is particle–particle on a hash grid, excluding neighbours within two grid rings, with radius max(thickness, 0.5h). It's basic and doesn't stop edges passing through each other.
- **Cusick preview scene.** A 300 mm specimen is cut from an n×n grid using a disc mask. Particles within the 180 mm disc are pinned, standing in for the top and bottom clamp discs. The specimen starts flat, with no symmetry-breaking noise. Anisotropy already reduces the symmetry to D2, and noise would make the number of folds random between meshes.
- **Drape coefficient.** DC = (A_shadow − A_disc)/(A_flat − A_disc). A_shadow comes from rasterising the triangles at 0.25 mm pixels, and A_flat is the flat mesh's own area, so the staircase edge of a coarse mesh doesn't bias DC.
- **Damping is numerical, not physical:** air damping 2 s⁻¹ and dashpots at 5% of critical. Drape is an equilibrium measurement, so damping only changes how fast the cloth settles. Friction on the rim makes the result slightly path-dependent.

### Frontend (2026-12-06)

- The owner wants a real app or website, not only Streamlit. The solver therefore writes portable output: a glTF 2.0 mesh (`.glb`, y-up, positions, normals and indices) and a JSON metrics file (`src/pinnal/export.py`, with no extra dependencies). Any web or mobile frontend can render these directly, for example with three.js or model-viewer. The frontend stack is not decided yet; see Open questions.

## Parameter sources

| Parameter | Value | Unit | Status | Source |
|---|---|---|---|---|
| areal_density | 0.18 | kg/m² | derived | 180 GSM spec (GSM/1000) |
| tensile_wale | 400 | N/m | assumed | Phase 1 placeholder, order of magnitude for cotton jersey at small strain |
| tensile_course | 150 | N/m | assumed | Phase 1 placeholder |
| shear | 20 | N/m | assumed | Phase 1 placeholder, KES range for cotton knits |
| bending_wale | 4.0e-6 | N·m | assumed | Phase 1 placeholder, ~0.04 gf·cm²/cm (KES) |
| bending_course | 2.0e-6 | N·m | assumed | Phase 1 placeholder, ~0.02 gf·cm²/cm (KES) |
| thickness (contact) | 0.6 | mm | assumed | typical single-jersey thickness |
| friction | 0.3 | – | assumed | – |
| air_damping | 2.0 | 1/s | numerical | settle speed only |
| spring_damping_ratio | 0.05 | – | numerical | settle speed only |
| bend_spring_factor | 1.0 | – | assumed | heuristic (no consistent mapping exists) |

All of these live in `params/phase1_placeholder.csv` and `NumericalParams`. Phase 3 replaces the material rows.

## Open questions

1. **Bending rigidity on diagonal hinges.** Currently √(B_wale·B_course). Pure cylinders about x or y never load the diagonal hinges, so this only affects twist and oblique bending. The Phase 2 cantilever and Cusick tests can check it.
2. **Friction coefficient, contact thickness and damping** are all assumed.
3. **Knit edge curl.** Single jersey curls at cut edges. Ignored in V0; it could be added as a rest angle θ₀ on the hinges.
4. **Self-collision radius scales with h** (0.5h). That makes it resolution-dependent, so it's off in the convergence study and reported separately.
5. **Frontend stack** for the app or website (see Frontend above).
6. **Drape has several possible fold patterns** (8 vs 9 nodes between meshes, and between solvers). Phase 2's Cusick test should average over seeded perturbations and report the node count. Proposed: 5 runs.
7. **XPBD's margin is thin:** 2.6% against a 3% tolerance. If Phase 3's real fabric parameters are stiffer, XPBD may need more substeps or more iterations per substep.

## Security review, Phase 1 (security-audit skill, guidance mode, 2026-12-06)

**No findings.** Phase 1 runs locally with one principal, the owner: no network service, no LLM call, and no untrusted input. The parameter CSV is parsed with `float()` and an allowlist of statuses, and export paths are fixed in code.

Hardening notes, none of which are vulnerabilities:
- `requirements.txt` pins versions but not hashes. Add `--require-hashes` (hash-locked requirements) before anything is deployed.
- `.claude/skills/*` holds vendored third-party tool code, and it is committed. The impeccable hooks are only active through `.claude/settings.local.json`, which is git-ignored, so a fresh clone runs no hooks. Re-review the vendored code whenever the tools are updated.
- Run logs contain local machine paths from Warp's startup banner, so `*.log` is git-ignored.

Carry these forward:
- Phase 4 swatch CSV uploads need schema validation.
- Phase 5 must keep the LLM's output schema-only and never let it produce physics numbers (hard rule 1).
- Once simulations are reachable from a web app, cap the grid size `n` and the simulated time on the server, because both are unbounded CPU cost today.

## Phase 1 results (2026-12-10)

Everything is reproducible with `scripts/phase1/*.py`, and the outputs are in `results/phase1/`. Tests: 39 fast tests (`pytest -m "not slow"`) and 10 slow acceptance tests (`pytest -m slow`) all pass. The placeholder fabric is from `params/phase1_placeholder.csv`, and all its values are assumed.

### A1, energy over 10,000 steps (hanging sheet, 30×30): pass

| Run | Max \|E−E₀\|/MgL | Largest rise between samples | Max above E₀ | Drift over run |
|---|---|---|---|---|
| Semi-implicit, dihedral, undamped (dt = 76 µs) | 1.6e-4 | 2.0e-5 | 1.5e-4 | 1.5e-5 |
| Semi-implicit, springs, undamped | 1.6e-4 | 2.9e-5 | 1.5e-4 | 2.5e-5 |
| Semi-implicit, dihedral, damped | n/a | −9.5e-8 (monotone) | 0 | n/a |
| XPBD, dihedral, damped (20 substeps) | n/a | 4.1e-7 | 0 | n/a |
| XPBD, dihedral, undamped (20 substeps) | n/a | 9.2e-5 | 4.8e-4 | n/a |

Plot: `results/phase1/energy.png`.

### A2, drape convergence (Cusick geometry, 300 mm specimen on a 180 mm disc): pass

| Configuration | n=30 | n=60 | n=90 | Verdict |
|---|---|---|---|---|
| **Semi-implicit + dihedral (reference)** | 0.3873 | 0.3331 | 0.3329 | **pass**: shrinking differences, 60→90 change 0.08% |
| XPBD + dihedral (40 substeps) | 0.4011 | 0.3532 | 0.3242 | report: **2.6% from the reference at 90 (limit 3%): pass** |
| XPBD + skip-one springs | 0.3166 | 0.1582 | 0.1068 | report: no convergence, as predicted (no linear bending stiffness) |
| Reference + self-collision, n=60 | | 0.3331 | | no effect, because the folds don't touch |

Caveats, recorded honestly:
- **The fold pattern is not mesh-converged.** The reference shows 8 nodes at n=60 and 9 at n=90, with the same DC. The very tight 0.08% agreement is partly coincidence, and the "observed order" from these three points is meaningless (7.4). DC is the brief's metric and it passes, but **Phase 2's Cusick test should report the node count and average DC over a few seeded perturbations**, as labs average several specimens.
- **Edge drop** (secondary metric, mean drop of the outermost 10 mm ring) shrinks with refinement but changes 2.3% from 60 to 90 on the reference, just above 2%. The radial profile otherwise converges (`results/phase1/convergence.png`).
- **n=30 is too coarse.** With h = 10.3 mm against a bending length (B/ρg)^(1/3) of about 10–13 mm, its fold pattern is irregular. Use n ≥ 60 for drape.

Plots: `results/phase1/convergence.png` and `drape_topview.png`. Meshes: `results/phase1/meshes/*.glb` plus JSON metrics.

### A3, stable timestep limit: documented

The semi-implicit (undamped) limit is the dt at which the run blows up, bisected between bounds:

| n | h (mm) | Estimate 2/ω_max (µs) | Empirical dt_crit (µs) | Ratio |
|---|---|---|---|---|
| 30 | 10.34 | 152.8 | 205.9 | 1.35 |
| 60 | 5.08 | 75.1 | 101.2 | 1.35 |
| 90 | 3.37 | 49.8 | 67.1 | 1.35 |

- The limit is the same for both bending models, because stretch springs dominate ω_max. It scales with h, as dt_crit ∝ h·√(ρ_A/K) predicts.
- The Gershgorin estimate is consistently conservative by a factor of 1.35. The production runs use 0.5 × the estimate.
- XPBD: see the decision above. It stays bounded at every step, but its accuracy limits the step size, and the per-step results are in `results/phase1/xpbd_large_steps.csv`.

### Performance (CPU, i5-8265U, Warp CPU backend)

- A 90×90 drape takes about 4 minutes with semi-implicit Euler (81 substeps per 2 ms frame) and about 3 minutes with XPBD at 40 substeps.
- About 10 s of simulated time is needed to settle.
- A GPU would mainly help Phase 4, where calibration runs many drapes.

## Deferred until after 2026-12-17 (owner request, 2026-12-13)

- **n=120 drape convergence run.** This is the final A2 check: the finest three meshes, 60/90/120, with the 2% limit. Run it with `python scripts/phase1/convergence.py` (without `--skip-120`). Until then, A2 shows the 30/60/90 view only and is not final.
- **The full slow test suite** (`pytest -m slow`), which includes the same n=120 run.
- Remaining checks run one at a time, with a time estimate given before each.

## Poisson contraction: orthotropic membrane term (owner decisions, 2026-12-16)

- **The gap.** With angle-based shear (Phase 2), uniaxial stretch kept the cell corners square and nothing coupled tension to lateral contraction, so the lattice's Poisson ratio was 0. The 50 mm free-edge strip stayed 50.0 mm wide at 60%, and the force matched the input T(ε) to 10⁻⁶: the stretch "test" returned its own input.
- **Model (owner choice: orthotropic membrane, not tuned cross springs or an ad-hoc lateral force).** ψ = Ψ_c(ε_c) + Ψ_w(ε_w) + λ ε_c ε_w + G γ²/2 per area. The λ term lives on the existing shear corners (E = λ h²/4 · ε_c ε_w per corner, using that corner's own course and wale edges), so the mesh doesn't change. Derivation and closed form are in `cloth/material.py`.
- **Meaning of the inputs (owner choice).** `tension_curves.csv` holds **free-edge EN 14704-1 curves**, the thing a lab measures. One new parameter per fabric, `poisson_wale` (ν_w, width strain / length strain under a wale pull). The solver's internal law is Ψ'(ε) = T(ε) + (λ²/K_other) ε, which makes an ideal uniform free-edge pull reproduce T exactly at every strain (the lateral edge sits in the linear compression branch). Closed form: K_c = S_c S_w / (S_w − S_c ν_w²), λ = ν_w K_c, K_w = S_w + ν_w λ. Consequences: ν_c = ν_w S_c / S_w (Maxwell reciprocity automatically), λ² < K_c K_w (positive-definite energy), and validity needs S_w > S_c ν_w².
- **Values (owner choice, assumed):** cotton jersey 0.6, cotton-elastane 0.5, polyester interlock 0.4. These are placeholders pending measured strip widths.
- **Stretch test grips** (`virtual_tests/stretch.py`): `clamped` is the real test, `roller` (ends slide sideways) is the validation, `lock` checks the internal law. Roller must reproduce T(ε) and the width (1 − ν ε) w₀; clamped is computed. The grips stop the ends contracting, so the strip necks into an hourglass and needs a little more force than T. The precompute stores the clamped curves, the roller check and the strip shape at every step for the app.
- **Tests** (`tests/test_membrane.py`): closed form and reciprocity; ν = 0 changes nothing; coupling force = −∇E by finite differences; roller reproduces T within 0.2% and the width within 0.05 mm (wale and course); lock reproduces the internal law; clamped is an hourglass and stiffer than T but within 30%; XPBD refuses λ > 0.
- **XPBD** raises `NotImplementedError` when ν > 0. λ ε_c ε_w is indefinite on its own, so it isn't a valid XPBD constraint (it would need a combined per-corner membrane constraint). Every virtual test uses semi-implicit Euler.
- **Knock-on:** the membrane applies to drape too, so drape results computed before 2026-12-16 are stale. Re-run every drape on the new model (about 78 min each on this laptop, measured; one at a time).
- **Open:** ν is constant, but real knits change ν with strain. A strain-dependent coupling, and recovery/hysteresis (EN 14704-1 cycling, yarn friction), are later steps.

## Catalogue: 3 → 9 knits, and parameter citations (owner decisions, 2026-12-16)
- **New fabrics** (`catalog/fabrics.json`, `params/*.csv`): 1x1 rib 95/5 cotton-elastane 220 GSM, cotton pique 200, brushed fleece 60/40 cotton-polyester 300, French terry 95/5 cotton-elastane 340, cotton-modal jersey 50/50 160, polyester-elastane jersey 90/10 180. Attribute scores, shear, bending, wicking and capacity are `assumed` placeholders chosen by analogy with the V0 fabrics (reasons in each row's source). None is precomputed yet; each needs a drape + stretch + wicking run, one at a time. They have no `poisson_wale` row, so they get ν = 0 until the owner picks values.
- **Cited stretch points:** the rib's and French terry's 10/15/20 % tension points are derived from Idris et al. 2024 (JFBI 17(1), Table 5, samples R1 and T1). That paper measured an ASTM D4964 loop 75 mm wide, so two plies carry the load: per-ply tension = load / (2 × 0.075 m) = load × 6.667 N/m (owner's choice). The paper's samples weigh 247 and 348 GSM, against 220 and 340 here. Points above 20 % stay assumed.
- **Not yet applied:** the owner also approved replacing cotton_elastane_200's 10–20 % points with Idris S1 (95/5 single jersey). That's held back so the drape in progress isn't changed mid-run. It changes a precomputed fabric, so its stretch and drape must be re-run afterwards.
- **Citations** (`params/citations.csv`, `src/pinnal/rag/`): a citation is shown only if `rag/verify.py` passes. The quote must be in the indexed passage, the number in the quote, and number × factor must equal the parameter within 0.5 %. 12 rows, all verified. Corpus: 4 open-access PDFs in `corpus/pdf`, sha256-pinned in `corpus/manifest.json`. Four more approved papers (Assefa 2020, Kim 2023, Beltwide 2002, Chatterjee 2014) block automated download; the owner has to fetch them by hand.
- **LLM lists:** `STRUCTURES` gains pique, fleece and french_terry, and `FIBRES` gains modal (owner decision, reversing the earlier "catalogue-only" choice). `data/llm/*` was regenerated: new phrasings for the new knits and modal, fleece and French terry never "lightweight" (240–350 GSM), and gold fabrics now ranked over all 9. **Earlier base / few-shot / LoRA numbers were measured on the old prompt and test set and aren't comparable; re-upload `data/llm/*` to Colab and retrain the LoRA.**
- **Tests:** catalogue, matcher and API tests now hold for any number of fabrics. For example, sportswear must pick a polyester-containing fabric rather than one fixed id (with 9 fabrics the polyester-elastane jersey wins).
- **Ollama on this laptop (2026-12-17):** Ollama 0.40.17 turns its Vulkan GPU backend on by default. The GeForce MX250 lacks 16-bit storage, so every model load crashed (`0xe06d7363`), chat included. Fixed by setting the user environment variable `OLLAMA_VULKAN=0` and restarting Ollama, so it runs on the CPU again. After that the citation index was rebuilt with nomic-embed-text: 204 chunks, 768-dim, hybrid search.
- **Precompute, 2026-12-17:** all 9 fabrics have drape, stretch and wicking results on the Poisson membrane model. Drape coefficients: fleece 0.500, French terry 0.420, pique 0.418, cotton-elastane (S1) 0.338, rib 0.321, cotton-modal 0.297, poly-elastane 0.292. Runs took 31–59 min each.

## Security review, capstone push (security-audit skill, guidance mode, 2026-12-17)

Scope: the API (`src/pinnal/api/app.py`), citation retrieval (`src/pinnal/rag/`, `scripts/rag_*.py`, `scripts/fetch_corpus.py`), how the web app renders citation passages, and the commit set. **No confirmed findings.**
- **Path handling:** `/api/fabrics/{id}` allowlists the id against the catalogue before building any path. Corpus loading refuses files that aren't in the manifest, have a changed sha256, escape `corpus/`, or exceed 30 MB / 200 pages. `fetch_corpus.py` checks the destination path, caps downloads at 30 MB and keeps a file only if its sha256 matches.
- **Untrusted text (prompt injection, XSS):** retrieved passages never reach the LLM, so no model reads them. React renders them as text in `<pre>` (there is no `dangerouslySetInnerHTML` in `web/src`), so a passage can't inject HTML. Citations are written by a person and checked by the verifier.
- **Resource limits:** queries are capped at 1000 characters, and the LLM call has a 90 s timeout. The API binds to 127.0.0.1, and CORS allows only the dev origin.
- **Commit set:** a scan found no secrets, keys, tokens, email addresses or local user paths. `.env*`, logs, crash dumps and machine caches are gitignored. The corpus PDFs stay out of git because their licences are unverified.
- **Hardening note (not a vulnerability):** `/api/query` has no rate limit. That's fine for a localhost demo, but add one before exposing the API beyond the laptop.
