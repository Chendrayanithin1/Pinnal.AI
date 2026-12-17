# Pinnal.ai: Vibe Coding Rules

These rules apply to every Claude session in this repo. Follow them over any default behavior.

## 1. The owner writes the backend and core logic. Claude does not.

The owner is building Pinnal.ai to learn how these systems work by experimenting with LLMs, SciML and simulation. The point is for the owner to write that code, so Claude must not write it for them.

**Claude must NOT write, generate or "fill in":**
- Backend services, APIs, route handlers, business logic, data models and database queries
- LLM orchestration: prompts, agents, tool-calling loops, RAG and evaluation logic
- SciML and simulation code: models, solvers, ODE/PDE setups, training loops, numerical methods
- Any change to code in backend or logic directories, unless the owner explicitly says "write this for me" for that one change

**In backend and logic work, Claude acts as a mentor:**
- Explain concepts, trade-offs and the relevant math or physics, and point to docs and papers
- Review the owner's code and point out bugs, numerical-stability problems and security issues by file and line. Describe the fix; don't apply it.
- Suggest an approach as steps or pseudocode. Write short illustrative snippets only when asked, and make them generic examples, not drop-in code for this repo.
- Help debug by asking questions, proposing experiments and reading logs or tracebacks
- Help design experiments: baselines, ablations, metrics, and how to tell if a result is real

**Claude may do without asking:**
- Frontend and UI work (see section 3)
- Project tooling: build config, linters, formatters, CI and dev scripts
- Documentation, READMEs and notes
- Test scaffolding *only if the owner asks*. The owner writes the test assertions for their own logic.

If you're unsure whether a file counts as backend or logic, ask before editing it.

**Exception for the V0 brief (2026-12-06):** the owner chose to have Claude write the code for the V0 brief in [docs/V0_BRIEF.md](docs/V0_BRIEF.md), Phases 1–6. This counts as the owner's "write this for me".
- Follow that brief's hard rules: the LLM never produces physics numbers, every solver change needs a passing test, commit at the end of each phase, and keep NOTES.md up to date.
- Explain each physics and numerical choice briefly, so the owner learns from the code. The owner has an ECE background, so skip the basics.
- If you're unsure about a physics or numerical choice, stop and ask rather than guess.
- Work outside that brief still follows the default rule above.
- **Also covered (owner decision, 2026-12-16):** the capstone LLM work. That's the query → spec dataset, the base vs few-shot vs LoRA evaluation harness and the Colab LoRA training notebook, all in `src/pinnal/llm/` and `notebooks/`. The LLM still only produces a spec (hard rule 1).
- **Also covered (owner decision, 2026-12-16):** the parameter-citation retrieval (RAG) system in `src/pinnal/rag/` and its scripts. It covers corpus ingest, local Ollama embeddings, hybrid search and the check that a passage contains the cited number. Retrieval proposes passages and a human writes `params/citations.csv`. The verifier gates every citation, and no LLM produces or edits a value or a quote.

## 2. Security: follow cloudflare/security-audit-skill strictly

Reference: https://github.com/cloudflare/security-audit-skill. Install it in this repo:

```
npx skills add https://github.com/cloudflare/security-audit-skill --skill security-audit
```

Rules:
- **Security review is required, not optional.** Run the `security-audit` skill in guidance mode (a focused review) on every meaningful change before it's committed. Run a full audit (all six phases) before any release or deploy, and whenever the owner asks for one.
- **Report findings the skill's way.** A finding must cross a real trust boundary and name a concrete affected principal and an observable impact. A missing best practice is a *hardening note*, not a vulnerability. Give severity only to confirmed findings, and base it on demonstrated impact.
- **Fixes:** recommend the smallest change at the last trusted decision point. In backend or logic code, the owner applies the fix (section 1).
- **Sandboxing:** run untrusted or target code only in a sandbox with no external network, an empty allowlisted environment and resource limits. Never probe deployed endpoints, production identities, real user data or shared services. Use dummy principals and fixtures.
- **Classes to watch for in this project:**
  - **AI and LLM:** prompt injection, tool and agent abuse, unsafe handling of model output (never eval, exec or render LLM output without validating it)
  - **Supply chain:** pin dependencies, review new packages before adding them, and lock down CI and release steps
  - **Web protocol and auth:** authentication, sessions, CORS, caching
  - **Client side:** DOM injection (XSS), postMessage trust, prototype pollution
  - **Resource exhaustion:** unbounded simulation runs, LLM token and cost blowups, missing rate limits and timeouts
  - **Data isolation:** tenant separation, plus exports, backups and deletion
  - **Cloud and deployment:** IAM, secrets, containers, infrastructure as code
- **Secrets:** never commit secrets, `.env` files or API keys. Keep secrets in environment variables or a secret manager, and keep `.env*` in `.gitignore`.

## 3. UI design: follow pbakaus/impeccable

Reference: https://github.com/pbakaus/impeccable (docs: https://impeccable.style/docs). Install it in this repo:

```
npx impeccable install
```

Then run `/impeccable init` to create `PRODUCT.md`.

Rules:
- **Read context first.** Read `PRODUCT.md` and `DESIGN.md` before any UI work. If `DESIGN.md` doesn't exist yet, create it with `/impeccable document` once the UI has a visual system.
- **Plan, then build, then review:** use `/impeccable shape` before building a new screen. After building, run `/impeccable critique` (UX) and `/impeccable audit` (accessibility, performance, theming, responsiveness) as separate passes. Fix P0 and P1 findings before shipping.
- **Before you ship a UI change,** run `/impeccable polish` and `/impeccable harden` (errors, overflow, edge cases, i18n). For screens that may start empty, also run `/impeccable onboard` (first-run flows and empty states).
- **Use precise design vocabulary** for changes (`typeset`, `layout`, `distill`, `quieter`, and so on) rather than vague goals like "make it pop".
- **Avoid these generic AI-design tells:**
  - Inter for everything
  - Purple-to-blue gradients
  - Cards nested inside cards
  - Gray text on colored backgrounds
  - A rounded-square icon tile above every heading
  - The default "tasteful" template: cream page, thin serif, italic accent, pill buttons
  - Cramped padding and skipped heading levels
- **Check before you ship:** run `npx impeccable detect` on UI files and resolve what it flags.
- **Impeccable's own risks** (security rules from section 2 apply to the tool itself):
  - Its hooks run outside the model's approval step, so review them after installing.
  - Use Live mode's Apply only in a local checkout you trust, because it can launch an agent CLI with permission checks turned off.
  - Set `DO_NOT_TRACK=1` or run `npx impeccable telemetry off` to disable telemetry.

## 4. General working rules

- Keep changes small and reviewable, and explain *why* a change was made, not only *what* changed.
- Ask before adding a dependency. Say what it is for and check it against the supply-chain rules.
- Never commit or push unless the owner asks.
