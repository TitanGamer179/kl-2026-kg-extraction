"""CoNLL04 loading/preparation and TF-IDF nearest-neighbour few-shot example selection."""
from __future__ import annotations

import json
import re
from pathlib import Path

from .common import DATA_PROC, DATA_RAW, ENTITY_NAMES, norm_key

SPLITS = {"train": "conll04_train.json", "dev": "conll04_dev.json", "test": "conll04_test.json"}


def detok(tokens: list[str]) -> str:
    s = " ".join(tokens)
    s = s.replace("-LRB-", "(").replace("-RRB-", ")")
    s = s.replace("` ` ", '"').replace(" ' '", '"').replace("` `", '"').replace("' '", '"')
    s = s.replace("`` ", '"').replace(" ''", '"').replace("``", '"').replace("''", '"')
    s = re.sub(r"\s+([.,;:!?%)\]}])", r"\1", s)
    s = re.sub(r"([(\[{$])\s+", r"\1", s)
    s = re.sub(r"\s+('(?:s|t|re|ve|ll|d|m))\b", r"\1", s)
    return s


def convert_split(raw: list[dict], split: str) -> list[dict]:
    out = []
    for i, ex in enumerate(raw):
        toks = ex["tokens"]
        ents = []
        for e in ex["entities"]:
            text = detok(toks[e["start"]:e["end"]])
            ents.append({"text": text, "type": ENTITY_NAMES[e["type"]], "start": e["start"], "end": e["end"]})
        triples = []
        seen = set()
        for r in ex["relations"]:
            h, t = ents[r["head"]], ents[r["tail"]]
            key = (norm_key(h["text"]), r["type"], norm_key(t["text"]))
            if key in seen:
                continue
            seen.add(key)
            triples.append({
                "subject": h["text"], "subject_type": h["type"],
                "predicate": r["type"],
                "object": t["text"], "object_type": t["type"],
                "key": list(key),
            })
        out.append({"id": f"{split}-{i:04d}", "text": detok(toks), "tokens": toks,
                    "entities": ents, "gold": triples})
    return out


def prepare(raw_dir: Path = DATA_RAW, out_dir: Path = DATA_PROC) -> dict[str, int]:
    out_dir.mkdir(parents=True, exist_ok=True)
    stats = {}
    for split, fname in SPLITS.items():
        raw = json.loads((raw_dir / fname).read_text(encoding="utf-8"))
        recs = convert_split(raw, split)
        with open(out_dir / f"{split}.jsonl", "w", encoding="utf-8") as f:
            for r in recs:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        stats[split] = len(recs)
        stats[f"{split}_triples"] = sum(len(r["gold"]) for r in recs)
        stats[f"{split}_no_relation_sentences"] = sum(1 for r in recs if not r["gold"])
    return stats


def load(split: str, proc_dir: Path = DATA_PROC) -> list[dict]:
    with open(proc_dir / f"{split}.jsonl", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


class ExampleSelector:
    """Selects few-shot examples ONLY from the training split (TF-IDF cosine kNN)."""

    def __init__(self, train: list[dict], k: int = 8, mode: str = "knn"):
        from sklearn.feature_extraction.text import TfidfVectorizer

        self.train, self.k, self.mode = train, k, mode
        self.vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, lowercase=True)
        self.mat = self.vec.fit_transform([r["text"] for r in train])
        # fixed set: deterministic spread over train, half with relations
        with_rel = [r for r in train if r["gold"]]
        without = [r for r in train if not r["gold"]]
        n_wo = max(1, k // 4) if without else 0
        self.fixed = with_rel[: k - n_wo] + without[:n_wo]

    def select(self, text: str) -> list[dict]:
        if self.mode == "fixed":
            return self.fixed
        sims = (self.mat @ self.vec.transform([text]).T).toarray().ravel()
        idx = sims.argsort()[::-1][: self.k]
        # most similar example goes last (closest to the query)
        return [self.train[i] for i in idx[::-1]]
