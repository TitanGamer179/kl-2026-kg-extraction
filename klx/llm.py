"""LLM back-ends: Ollama (local, GGUF), any OpenAI-compatible server/API, and a deterministic
mock used ONLY to smoke-test the pipeline (its numbers must never be reported)."""
from __future__ import annotations

import hashlib
import json
import os
import random
import time


class LLMError(RuntimeError):
    pass


class BaseLLM:
    name = "base"

    def generate(self, messages: list[dict], temperature: float, seed: int,
                 max_tokens: int = 400, meta: dict | None = None) -> dict:
        raise NotImplementedError


class OllamaLLM(BaseLLM):
    def __init__(self, model: str = "mistral:7b-instruct", host: str | None = None,
                 json_mode: bool = False, top_p: float = 0.95, num_ctx: int = 4096):
        self.model = model
        self.host = host or os.environ.get("OLLAMA_HOST", "http://localhost:11434")
        if not self.host.startswith("http"):
            self.host = "http://" + self.host
        self.json_mode, self.top_p, self.num_ctx = json_mode, top_p, num_ctx
        self.name = f"ollama_{model.replace(':', '-').replace('/', '-')}"

    def generate(self, messages, temperature, seed, max_tokens=400, meta=None):
        import requests

        body = {"model": self.model, "messages": messages, "stream": False,
                "options": {"temperature": temperature, "seed": seed, "num_predict": max_tokens,
                            "top_p": self.top_p if temperature > 0 else 1.0, "num_ctx": self.num_ctx}}
        if self.json_mode:
            body["format"] = "json"
        last = None
        for attempt in range(3):
            try:
                t0 = time.time()
                r = requests.post(f"{self.host}/api/chat", json=body, timeout=300)
                r.raise_for_status()
                d = r.json()
                return {"text": d["message"]["content"],
                        "prompt_tokens": d.get("prompt_eval_count", 0),
                        "completion_tokens": d.get("eval_count", 0),
                        "seconds": time.time() - t0}
            except Exception as e:  # noqa: BLE001
                last = e
                time.sleep(2 * (attempt + 1))
        raise LLMError(f"Ollama request failed: {last}")


class OpenAICompatLLM(BaseLLM):
    """llama.cpp server, vLLM, LM Studio, or a hosted API exposing /v1/chat/completions."""

    def __init__(self, model: str, base_url: str = "http://localhost:8080/v1",
                 api_key_env: str = "OPENAI_API_KEY", json_mode: bool = False):
        self.model, self.base_url, self.json_mode = model, base_url.rstrip("/"), json_mode
        self.api_key = os.environ.get(api_key_env, "none")
        self.name = f"openai_{model.replace(':', '-').replace('/', '-')}"

    def generate(self, messages, temperature, seed, max_tokens=400, meta=None):
        import requests

        body = {"model": self.model, "messages": messages, "temperature": temperature,
                "seed": seed, "max_tokens": max_tokens}
        if self.json_mode:
            body["response_format"] = {"type": "json_object"}
        last = None
        for attempt in range(3):
            try:
                t0 = time.time()
                r = requests.post(f"{self.base_url}/chat/completions", json=body, timeout=300,
                                  headers={"Authorization": f"Bearer {self.api_key}"})
                r.raise_for_status()
                d = r.json()
                u = d.get("usage", {})
                return {"text": d["choices"][0]["message"]["content"],
                        "prompt_tokens": u.get("prompt_tokens", 0),
                        "completion_tokens": u.get("completion_tokens", 0),
                        "seconds": time.time() - t0}
            except Exception as e:  # noqa: BLE001
                last = e
                time.sleep(2 * (attempt + 1))
        raise LLMError(f"OpenAI-compatible request failed: {last}")


def _rng(*parts) -> random.Random:
    h = hashlib.sha256("|".join(map(str, parts)).encode()).digest()
    return random.Random(int.from_bytes(h[:8], "big"))


class MockLLM(BaseLLM):
    """Noisy oracle built from the gold annotations. SMOKE TEST ONLY."""
    name = "mock"
    _INVENTED = ["Acme Corp", "John Doe", "Paris", "Mount Everest", "Jane Roe", "Globex"]
    _RELS = ["Work_For", "Kill", "OrgBased_In", "Live_In", "Located_In"]

    def generate(self, messages, temperature, seed, max_tokens=400, meta=None):
        rec, mode = meta["record"], meta["mode"]
        zero = mode == "zero"
        sysr = _rng(rec["id"], "sys", mode)
        smp = _rng(rec["id"], "smp", mode, temperature, seed)
        sampled = temperature > 0

        def draw():
            a, b, c = sysr.random(), smp.random(), smp.random()
            return b if (sampled and c < 0.25) else a

        p = dict(drop=0.40 if zero else 0.28, typ=0.12 if zero else 0.07, dirn=0.05, rel=0.08,
                 bound=0.10, hall=0.55 if zero else 0.40)
        out = []
        for g in rec["gold"]:
            if draw() < p["drop"]:
                continue
            t = {k: g[k] for k in ("subject", "subject_type", "predicate", "object", "object_type")}
            if draw() < p["typ"]:
                t["subject_type"] = "Other" if t["subject_type"] != "Other" else "Person"
            if draw() < p["dirn"]:
                t["subject"], t["object"] = t["object"], t["subject"]
                t["subject_type"], t["object_type"] = t["object_type"], t["subject_type"]
            if draw() < p["rel"]:
                t["predicate"] = self._RELS[int(draw() * len(self._RELS)) % len(self._RELS)]
            if draw() < p["bound"]:
                ws = t["object"].split()
                if len(ws) > 1:
                    t["object"] = ws[0]
            out.append(t)
        if draw() < p["hall"]:
            nm = self._INVENTED[int(draw() * len(self._INVENTED)) % len(self._INVENTED)]
            out.append({"subject": nm, "subject_type": "Person", "predicate": "Work_For",
                        "object": "Globex", "object_type": "Organization"})
        ents = rec["entities"]
        if len(ents) >= 2 and draw() < p["hall"]:
            a = ents[int(draw() * len(ents)) % len(ents)]
            b = ents[int(draw() * len(ents)) % len(ents)]
            if a["text"] != b["text"]:
                out.append({"subject": a["text"], "subject_type": a["type"],
                            "predicate": self._RELS[int(draw() * 5) % 5],
                            "object": b["text"], "object_type": b["type"]})
        text = json.dumps({"triples": out}, ensure_ascii=False)
        if smp.random() < 0.03:
            text = text[: max(1, len(text) // 2)]  # broken JSON
        pt = sum(len(m["content"]) for m in messages) // 4
        return {"text": text, "prompt_tokens": pt, "completion_tokens": len(text) // 4, "seconds": 0.01}


def make_llm(backend: str, model: str, **kw) -> BaseLLM:
    if backend == "ollama":
        return OllamaLLM(model=model, json_mode=kw.get("json_mode", False), host=kw.get("host"))
    if backend == "openai":
        return OpenAICompatLLM(model=model, base_url=kw.get("base_url") or "http://localhost:8080/v1",
                               json_mode=kw.get("json_mode", False))
    if backend == "mock":
        return MockLLM()
    raise ValueError(f"unknown backend {backend}")
