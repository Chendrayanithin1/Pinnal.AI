"""Local demo API with a stub LLM (no Ollama needed)."""

import json

import pytest
from fastapi.testclient import TestClient

from pinnal.api.app import create_app
from pinnal.catalog import load_catalog
from pinnal.llm.prompt import FEW_SHOT

SPORT = {"end_use": "sportswear", "wanted": {"moisture_wicking": 1.0, "quick_dry": 1.0}, "prefer_fibres": [],
         "avoid_fibres": [], "prefer_structure": None, "gsm_min": None, "gsm_max": None,
         "needs_followup": False, "followup_question": None}


class Stub:
    name, model = "stub", "stub"

    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = 0

    def chat(self, msgs):
        self.calls += 1
        return self.replies.pop(0) if self.replies else "nonsense"

    def available(self):
        return True


def client(replies):
    stub = Stub(replies)
    return TestClient(create_app(stub)), stub


def test_query_matches_polyester_for_sportswear():
    c, _ = client([json.dumps(SPORT)])
    r = c.post("/api/query", json={"query": "sweat-resistant sportswear"}).json()
    assert r["status"] == "matched" and "polyester" in load_catalog()[r["best"]].fibre
    assert len(r["ranking"]) == len(load_catalog()) and r["ranking"][0]["reasons"]
    assert "pre-simulated" in r["note"]


def test_invalid_model_output_retries_once_then_reports():
    c, stub = client(["not json", "still not json"])
    r = c.post("/api/query", json={"query": "x"}).json()
    assert r["status"] == "invalid" and stub.calls == 2 and r["attempts"] == 2


def test_followup_for_vague_requests():
    c, _ = client([json.dumps(FEW_SHOT[2][1])])
    r = c.post("/api/query", json={"query": "help me pick a fabric"}).json()
    assert r["status"] == "followup" and r["question"]


def test_query_length_is_capped():
    c, _ = client([])
    assert c.post("/api/query", json={"query": "x" * 1001}).status_code == 422
    assert c.post("/api/query", json={"query": ""}).status_code == 422


def test_match_endpoint_validates_edited_specs():
    c, _ = client([])
    assert "polyester" in load_catalog()[c.post("/api/match", json={"spec": SPORT}).json()["best"]].fibre
    bad = dict(SPORT, end_use="rocket")
    assert c.post("/api/match", json={"spec": bad}).status_code == 422


def test_fabric_ids_are_allowlisted():
    c, _ = client([])
    assert c.get("/api/fabrics/..%2F..%2Fsecrets").status_code == 404
    assert c.get("/api/fabrics/not_a_fabric").status_code == 404
    ids = {f["id"] for f in c.get("/api/fabrics").json()}
    assert ids == set(load_catalog())


def test_cors_only_allows_the_dev_app():
    c, _ = client([])
    ok = c.options("/api/fabrics", headers={"Origin": "http://localhost:5173", "Access-Control-Request-Method": "GET"})
    bad = c.options("/api/fabrics", headers={"Origin": "http://evil.example", "Access-Control-Request-Method": "GET"})
    assert ok.headers.get("access-control-allow-origin") == "http://localhost:5173"
    assert "access-control-allow-origin" not in bad.headers
