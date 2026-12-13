# Pinnal AI — V0 brief (owner-supplied, 2026-12-06)

Kept verbatim so every session follows the same brief. Approved amendments are at the bottom.

---

You are helping me build V0 of Pinnal AI: a physics-based simulator that predicts how a
knitted fabric will drape and stretch from its specification, calibrated against real
swatches from Tiruppur mills. I have an ECE background and know dynamical systems and
ODEs well; explain physics choices briefly, not basics.

## Goal of V0
Input: a natural-language fabric request ("soft, stretchy 180 GSM cotton-elastane jersey").
Output: a validated spec, a 3D drape simulation, a drape coefficient, and a
stretch-vs-force curve with an uncertainty band.

## Hard rules
1. The LLM never produces physics numbers. It only maps text to a spec that validates
   against a JSON schema. All physical parameters come from a parameter table with a
   source and a status (measured / literature / assumed) on every row.
2. Every solver change needs a passing test. No phase is done until its acceptance
   checks pass.
3. Start in plan mode: propose the folder structure and the Phase 1 plan, and wait for
   my approval before writing code.
4. Commit at the end of each phase with a clear message. Keep a running NOTES.md of
   decisions, open questions and parameter sources.
5. If you're unsure about a physics or numerical choice, stop and ask. Don't guess.

## Stack
Python 3.11, NVIDIA Warp (fall back to NumPy if no GPU), pytest, matplotlib, pydantic
for the schema, Streamlit for the demo UI. Use any LLM API through one thin
module I can swap.

## Phases (do them in order)

Phase 1: cloth solver
- Particle grid with structural, shear and bending springs; gravity; damping; pinned
  points; collision with a sphere and a disc; basic self-collision.
- Semi-implicit Euler first, then XPBD.
- Acceptance: energy doesn't blow up over 10,000 steps; drape converges as the mesh is
  refined (30x30 → 60x60 → 90x90); document the stable timestep limit.

Phase 2: virtual tests
- Simulated Cusick drape test (BS EN ISO 9073-9 geometry) → drape coefficient from the
  projected area.
- Uniaxial stretch test → force-extension curve.
- Cantilever bending test (ASTM D1388 geometry) → bending rigidity.
- Acceptance: each test is a repeatable script with fixed inputs and a saved output.

Phase 3: parameter table
- params/fabrics.csv: structure (single jersey, 1x1 rib, interlock), fibre (cotton,
  cotton-elastane, polyester), GSM range, and parameter ranges for bending, shear,
  tensile and density, each with source and status.
- Seed it from the Sperl et al. 2022 yarn-level fabrics dataset
  (http://mslab.es/projects/YarnLevelFabrics) and the Wang et al. 2011 cloth dataset.
  Ask me before downloading anything.
- A mapping layer from physical properties to solver parameters.

Phase 4: calibration
- calibration/ takes my measured swatch data (CSV: swatch_id, GSM, structure, fibre,
  drape_coefficient, force-extension points, bending length).
- Fit solver parameters by least squares; then make the solver differentiable with Warp
  and fit by gradient descent; compare the two.
- Hold out 2 swatches and report prediction error. Write a fake 6-swatch CSV for tests
  until I supply real data.

Phase 5: LLM front end
- pydantic schema: fibre blend %, yarn count (Ne), structure, GSM, finish.
- The LLM asks a follow-up question when the request is vague.
- A validator rejects impossible combinations (for example interlock below 150 GSM).

Phase 6: demo
- Streamlit app: request → spec → 3D drape render, stretch curve with uncertainty band,
  and two fabrics side by side.
- README covering method, calibration error and limitations.

## Out of scope for V0
Yarn-level simulation, surrogate neural networks, dyeing and finishing effects. Keep
the interfaces clean so these can be added later.

---

## Approved amendments

- **2026-12-06: Phase 1 decisions.** Warp runs on its CPU backend instead of a NumPy fallback, because the MX250 driver is too old for Warp on GPU. Springs take wale and course stiffness separately. Bending starts with skip-one springs, then adds dihedral bending in XPBD.
- **2026-12-06: Phase 2b, water tests.** Adds drop absorbency (AATCC 79), vertical wicking (AATCC 197) and horizontal wicking/spread (AATCC 198), built on the same grid. Wet fabric's effect on drape, moisture management (AATCC 195) and drying stay out of V0.
- **2026-12-06: Phase 6 frontend.** The owner wants a real app or website, not only Streamlit. The solver writes portable output (a glTF mesh plus JSON metrics) so any frontend can render it. The frontend stack is still to be decided (see NOTES.md).
