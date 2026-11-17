"""Prompt construction for zero-shot (E1) and few-shot (E2-E4) extraction."""
from __future__ import annotations

import json

SYSTEM_BASE = """You are an information extraction system. Extract relation triples from ONE English sentence.

Entity types: Person, Organization, Location, Other.

Relations you may use:
- Work_For: the subject person works for the object organization.
- Kill: the subject person killed the object person.
- OrgBased_In: the subject organization is based in the object location.
- Live_In: the subject person lives in (or is from) the object location.
- Located_In: the subject location is located in the object location.
{signature}
Rules:
- Copy subject and object text exactly as written in the sentence.
- Only output relations that the sentence explicitly states.
- Give the entity type of the subject and of the object.
- Answer with ONLY a JSON object, no explanation, in this format:
{{"triples": [{{"subject": "...", "subject_type": "...", "predicate": "...", "object": "...", "object_type": "..."}}]}}
- If the sentence states none of these relations, answer {{"triples": []}}."""

SIGNATURE = """
Type constraints: Work_For: Person->Organization; Kill: Person->Person; OrgBased_In: Organization->Location; Live_In: Person->Location; Located_In: Location->Location.
"""


def system_prompt(signature_in_prompt: bool = False) -> str:
    return SYSTEM_BASE.format(signature=SIGNATURE if signature_in_prompt else "")


def gold_answer(rec: dict) -> str:
    items = [{k: t[k] for k in ("subject", "subject_type", "predicate", "object", "object_type")}
             for t in rec["gold"]]
    return json.dumps({"triples": items}, ensure_ascii=False)


def build_messages(text: str, examples: list[dict] | None = None,
                   signature_in_prompt: bool = False) -> list[dict]:
    msgs = [{"role": "system", "content": system_prompt(signature_in_prompt)}]
    for ex in examples or []:
        msgs.append({"role": "user", "content": f"Sentence: {ex['text']}"})
        msgs.append({"role": "assistant", "content": gold_answer(ex)})
    msgs.append({"role": "user", "content": f"Sentence: {text}"})
    return msgs
