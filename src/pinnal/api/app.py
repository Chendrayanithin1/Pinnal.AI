"""Local API for the Pinnal V0 demo app.

    .venv\\Scripts\\python.exe -m uvicorn pinnal.api.app:app --host 127.0.0.1 --port 8000 --app-dir src

Endpoints:
  GET  /api/health            model availability
  POST /api/query  {query}    LLM -> validated spec -> deterministic match (or a follow-up question)
  POST /api/match  {spec}     validated spec (e.g. edited chips) -> match, no LLM
  GET  /api/fabrics           the catalogue, with whether precomputed results exist
  GET  /api/fabrics/{id}      precomputed results + every parameter with its source, status and
                              verified citation (document, page, quote, passage)
  GET  /assets/...            precomputed files (glTF drape, wicking frames)

Safety (local demo): it binds to 127.0.0.1, CORS allows only the dev app origin, the query
is capped at 1000 characters, and fabric ids are checked against the catalogue (no paths
from the client). No endpoint runs a simulation, so a request costs no unbounded CPU. The
model's text never reaches the client except as a validated spec.
"""

from __future__ import annotations

import json
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from ..catalog import load_catalog, parameter_provenance
from ..llm.provider import OllamaProvider, Provider, query_to_spec
from ..llm.spec_format import to_match_spec, validate
from ..match import rank
from ..rag.citations import load_verified

ROOT = Path(__file__).resolve().parents[3]
ASSETS = ROOT / "demo_assets"
DEV_ORIGINS = ["http://localhost:5173", "http://127.0.0.1:5173"]


class QueryIn(BaseModel):
    query: str = Field(min_length=1, max_length=1000)


class SpecIn(BaseModel):
    spec: dict


def create_app(provider: Provider | None = None) -> FastAPI:
    app = FastAPI(title="Pinnal V0 demo API", docs_url=None, redoc_url=None)
    app.add_middleware(CORSMiddleware, allow_origins=DEV_ORIGINS, allow_methods=["GET", "POST"],
                       allow_headers=["Content-Type"])
    llm = provider or OllamaProvider()
    catalog = load_catalog()
    # Parameters are served live from params/*.csv, not from the precomputed summary, so a
    # citation is always checked against the value the catalogue holds now. Only citations
    # that pass rag.verify are attached; failures are counted in /api/health.
    live = {f.id: parameter_provenance(f) for f in catalog.values()}
    cites, cite_errors = load_verified({(fid, r["name"]): r["value"] for fid, rows in live.items() for r in rows})

    def with_citation(fid: str, r: dict) -> dict:
        c = cites.get((fid, r["name"]))
        if c is None:
            return {**r, "citation": None}
        return {**r, "citation": {"doc_id": c.doc_id, "chunk_id": c.chunk_id, "page": c.page, "quote": c.quote,
                                  "quoted_number": c.quoted_number, "factor": c.factor, "derivation": c.derivation,
                                  "passage": c.passage[:4000], "document": c.document}}

    def match_payload(spec: dict) -> dict:
        ranking = rank(to_match_spec(spec), catalog)
        return {"status": "matched", "spec": spec, "best": ranking[0].fabric_id,
                "ranking": [{"fabric_id": m.fabric_id, "display_name": m.display_name, "score": round(m.score, 3),
                             "reasons": m.reasons} for m in ranking],
                "note": "Matched to the closest pre-simulated fabric (simulated offline)."}

    @app.get("/api/health")
    def health():
        ok = llm.available() if hasattr(llm, "available") else True
        return {"llm": getattr(llm, "name", "custom"), "model": getattr(llm, "model", None), "llm_ready": ok,
                "fabrics": len(catalog), "citations": len(cites), "citation_errors": len(cite_errors)}

    @app.post("/api/query")
    def query(body: QueryIn):
        r = query_to_spec(llm, body.query)
        if r.spec is None:
            return {"status": "invalid", "errors": r.errors[:5], "attempts": r.attempts,
                    "seconds": round(r.seconds, 2)}
        if r.spec["needs_followup"]:
            return {"status": "followup", "question": r.spec["followup_question"], "spec": r.spec,
                    "seconds": round(r.seconds, 2)}
        return {**match_payload(r.spec), "seconds": round(r.seconds, 2), "attempts": r.attempts}

    @app.post("/api/match")
    def match(body: SpecIn):
        spec, errs = validate(body.spec)
        if spec is None:
            raise HTTPException(422, {"errors": errs[:5]})
        if spec["needs_followup"]:
            return {"status": "followup", "question": spec["followup_question"], "spec": spec}
        return match_payload(spec)

    @app.get("/api/fabrics")
    def fabrics():
        return [{"id": f.id, "display_name": f.display_name, "gsm": f.gsm, "structure": f.structure,
                 "fibre": f.fibre, "precomputed": (ASSETS / f"demo_{f.id}" / "summary.json").exists()}
                for f in catalog.values()]

    @app.get("/api/fabrics/{fabric_id}")
    def fabric(fabric_id: str):
        if fabric_id not in catalog:  # allowlist: never build a path from client input otherwise
            raise HTTPException(404, "unknown fabric")
        p = ASSETS / f"demo_{fabric_id}" / "summary.json"
        if not p.exists():
            raise HTTPException(404, "no precomputed results for this fabric yet")
        data = json.loads(p.read_text(encoding="utf-8"))
        data["asset_base"] = f"/assets/demo_{fabric_id}/"
        ran_with = {r["name"]: r["value"] for r in data.get("parameters", [])}
        data["parameters"] = [with_citation(fabric_id, r) for r in live[fabric_id]]
        # Honesty: name any number that changed after these results were simulated.
        data["parameters_changed"] = [r["name"] for r in live[fabric_id]
                                      if r["name"] not in ran_with or abs(ran_with[r["name"]] - r["value"]) > 1e-12 * max(1, abs(r["value"]))]
        return data

    ASSETS.mkdir(exist_ok=True)
    app.mount("/assets", StaticFiles(directory=ASSETS), name="assets")
    return app


app = create_app()
