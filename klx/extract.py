"""Run the LLM over a split (with on-disk cache), parse structured output, normalise triples."""
from __future__ import annotations

import json
import re
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

from .common import Triple, canon_pred, canon_type, norm_key
from .prompts import build_messages


@dataclass
class RunOutput:
    sid: str
    valid_json: bool
    triples: list[Triple] = field(default_factory=list)
    n_raw: int = 0
    n_bad_predicate: int = 0     # predicate outside controlled vocabulary
    n_malformed: int = 0         # item missing subject/object/predicate
    prompt_tokens: int = 0
    completion_tokens: int = 0
    seconds: float = 0.0


def parse_response(text: str) -> tuple[bool, list]:
    """Lenient JSON extraction. Returns (valid, list_of_items)."""
    if not isinstance(text, str):
        return False, []
    t = text.strip()
    t = re.sub(r"^```(?:json)?\s*|\s*```$", "", t, flags=re.I)
    a, b = t.find("{"), t.rfind("}")
    if a < 0 or b <= a:
        return False, []
    cand = t[a:b + 1]
    for attempt in (cand, re.sub(r",\s*([}\]])", r"\1", cand)):
        try:
            obj = json.loads(attempt)
        except Exception:  # noqa: BLE001
            continue
        if isinstance(obj, dict) and isinstance(obj.get("triples"), list):
            return True, obj["triples"]
        return False, []
    return False, []


def normalise_items(items: list) -> tuple[list[Triple], int, int]:
    out, seen, bad_pred, malformed = [], set(), 0, 0
    for it in items:
        if not isinstance(it, dict):
            malformed += 1
            continue
        s, o, p = it.get("subject"), it.get("object"), it.get("predicate")
        if not (isinstance(s, str) and isinstance(o, str) and isinstance(p, str)):
            malformed += 1
            continue
        sk, ok = norm_key(s), norm_key(o)
        if not sk or not ok:
            malformed += 1
            continue
        cp = canon_pred(p)
        if cp is None:
            bad_pred += 1
            continue
        t = Triple(sk, cp, ok, canon_type(it.get("subject_type")), canon_type(it.get("object_type")),
                   s.strip(), o.strip())
        if t.key in seen:
            continue
        seen.add(t.key)
        out.append(t)
    return out, bad_pred, malformed


def to_run_output(sid: str, rec: dict) -> RunOutput:
    ok, items = parse_response(rec.get("text", ""))
    ts, bp, mal = normalise_items(items) if ok else ([], 0, 0)
    return RunOutput(sid, ok, ts, len(items), bp, mal, rec.get("prompt_tokens", 0),
                     rec.get("completion_tokens", 0), rec.get("seconds", 0.0))


def run_name(split: str, mode: str, temperature: float, seed: int) -> str:
    return f"{split}_{mode}_t{temperature:g}_s{seed}"


def run_extraction(llm, records: list[dict], out_path: Path, mode: str, temperature: float, seed: int,
                   selector=None, signature_in_prompt: bool = False, workers: int = 2,
                   max_tokens: int = 400, progress: bool = True) -> dict[str, dict]:
    """mode: 'zero' | 'few'. Resumable: already-answered sentence ids are skipped."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done: dict[str, dict] = {}
    if out_path.exists():
        for line in out_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                d = json.loads(line)
                done[d["sid"]] = d
    todo = [r for r in records if r["id"] not in done]
    lock = threading.Lock()
    counter = {"n": 0}

    def work(rec):
        examples = selector.select(rec["text"]) if (mode == "few" and selector) else None
        msgs = build_messages(rec["text"], examples, signature_in_prompt)
        res = llm.generate(msgs, temperature, seed, max_tokens, meta={"record": rec, "mode": mode})
        res["sid"] = rec["id"]
        with lock:
            with open(out_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(res, ensure_ascii=False) + "\n")
            done[rec["id"]] = res
            counter["n"] += 1
            if progress and counter["n"] % 25 == 0:
                print(f"  [{out_path.name}] {counter['n']}/{len(todo)}", flush=True)

    if todo:
        with ThreadPoolExecutor(max_workers=workers) as ex:
            list(ex.map(work, todo))
    return done


def load_run(path: Path, records: list[dict]) -> dict[str, RunOutput]:
    raw: dict[str, dict] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            d = json.loads(line)
            raw[d["sid"]] = d
    missing = [r["id"] for r in records if r["id"] not in raw]
    if missing:
        raise FileNotFoundError(f"{path.name}: {len(missing)} sentences without output (e.g. {missing[:3]})")
    return {r["id"]: to_run_output(r["id"], raw[r["id"]]) for r in records}
