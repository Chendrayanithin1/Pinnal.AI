"""One thin, swappable interface between Pinnal and a language model (brief: "use any LLM
through one thin module I can swap"), plus the query -> spec step built on it.

Swap models by passing a different Provider. Ollama (local, offline) is the default;
anything with a `chat(messages) -> str` method works, including a stub in tests.
"""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Protocol

from .prompt import messages
from .spec_format import parse_model_output


class Provider(Protocol):
    name: str

    def chat(self, msgs: list[dict]) -> str: ...


@dataclass
class OllamaProvider:
    """Local model via Ollama's HTTP API (http://127.0.0.1:11434). Standard library only.
    temperature 0 and a fixed seed, so the demo answers the same query the same way."""

    model: str = "qwen2.5:3b"
    host: str = "http://127.0.0.1:11434"
    timeout_s: float = 90.0
    name: str = "ollama"

    def chat(self, msgs: list[dict]) -> str:
        # num_gpu 0: run on CPU. The laptop's MX250 has a driver too old for Ollama's GPU
        # runner, and offloading to it crashes the model server (0xe06d7363).
        # keep_alive: keep the model loaded so a live demo never pays the ~18 s load again.
        body = json.dumps({"model": self.model, "messages": msgs, "stream": False, "format": "json",
                           "keep_alive": "30m",
                           "options": {"temperature": 0, "seed": 2026, "num_predict": 300, "num_gpu": 0}}).encode()
        req = urllib.request.Request(f"{self.host}/api/chat", data=body,
                                     headers={"Content-Type": "application/json"}, method="POST")
        with urllib.request.urlopen(req, timeout=self.timeout_s) as r:  # noqa: S310 (fixed local URL)
            return json.loads(r.read().decode())["message"]["content"]

    def available(self) -> bool:
        try:
            with urllib.request.urlopen(f"{self.host}/api/tags", timeout=3) as r:  # noqa: S310
                tags = json.loads(r.read().decode())
            return any(m.get("name", "").startswith(self.model) for m in tags.get("models", []))
        except (urllib.error.URLError, OSError, ValueError):
            return False


@dataclass
class SpecResult:
    spec: dict | None
    errors: list[str]
    raw: str
    attempts: int
    seconds: float


def query_to_spec(provider: Provider, query: str, few_shot: bool = True, retries: int = 1) -> SpecResult:
    """Ask the model for a spec, validate it strictly, retry once on invalid output. The
    model's text is never executed or rendered; only a validated spec leaves this function."""
    t0 = time.time()
    raw, errs = "", ["no attempt"]
    for attempt in range(1, retries + 2):
        try:
            raw = provider.chat(messages(query, few_shot=few_shot))
        except (urllib.error.URLError, OSError, TimeoutError, KeyError, ValueError) as e:
            return SpecResult(None, [f"model unavailable: {type(e).__name__}"], "", attempt, time.time() - t0)
        spec, errs = parse_model_output(raw)
        if spec is not None:
            return SpecResult(spec, [], raw, attempt, time.time() - t0)
    return SpecResult(None, errs, raw, retries + 1, time.time() - t0)
