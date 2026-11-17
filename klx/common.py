"""Constants, ontology signature and text normalisation shared by all modules."""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = ROOT / "data" / "raw"
DATA_PROC = ROOT / "data" / "processed"
RESULTS = ROOT / "results"
SHAPES_FILE = ROOT / "ontology" / "shapes.ttl"
VOCAB_FILE = ROOT / "ontology" / "vocab.ttl"

EX_NS = "http://example.org/kl#"

# CoNLL04 entity codes -> controlled vocabulary names
ENTITY_NAMES = {"Peop": "Person", "Org": "Organization", "Loc": "Location", "Other": "Other"}
ENTITY_TYPES = ["Person", "Organization", "Location", "Other"]

# relation -> (domain, range); this is the *ontology* signature enforced by SHACL
RELATIONS = {
    "Work_For": ("Person", "Organization"),
    "Kill": ("Person", "Person"),
    "OrgBased_In": ("Organization", "Location"),
    "Live_In": ("Person", "Location"),
    "Located_In": ("Location", "Location"),
}
# relation name -> RDF property local name
PROP_NAMES = {
    "Work_For": "workFor",
    "Kill": "kill",
    "OrgBased_In": "orgBasedIn",
    "Live_In": "liveIn",
    "Located_In": "locatedIn",
}
PROP_TO_REL = {v: k for k, v in PROP_NAMES.items()}

_TYPE_ALIASES = {
    "person": "Person", "people": "Person", "peop": "Person", "per": "Person", "human": "Person",
    "organization": "Organization", "organisation": "Organization", "org": "Organization",
    "company": "Organization",
    "location": "Location", "loc": "Location", "place": "Location", "gpe": "Location",
    "other": "Other", "misc": "Other", "miscellaneous": "Other",
}
_PRED_ALIASES = {
    "workfor": "Work_For", "worksfor": "Work_For",
    "kill": "Kill", "kills": "Kill", "killed": "Kill",
    "orgbasedin": "OrgBased_In", "organizationbasedin": "OrgBased_In",
    "organisationbasedin": "OrgBased_In",
    "livein": "Live_In", "livesin": "Live_In",
    "locatedin": "Located_In",
}


def canon_type(s: str | None) -> str | None:
    if not isinstance(s, str):
        return None
    return _TYPE_ALIASES.get(re.sub(r"[^a-z]", "", s.lower()))


def canon_pred(s: str | None) -> str | None:
    if not isinstance(s, str):
        return None
    return _PRED_ALIASES.get(re.sub(r"[^a-z]", "", s.lower()))


def words(s: str) -> list[str]:
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode().lower()
    return re.findall(r"[a-z0-9]+", s)


def norm_key(s: str) -> str:
    """Normalised entity key: lower-case alphanumeric words, leading 'the' removed.
    'U.S.' and 'U . S .' both give 'u s'."""
    w = words(s)
    if len(w) > 1 and w[0] == "the":
        w = w[1:]
    return " ".join(w)


def is_supported(key: str, sentence_words: list[str]) -> bool:
    """True iff the entity word sequence occurs contiguously in the sentence."""
    kw = key.split()
    if not kw:
        return False
    n = len(kw)
    return any(sentence_words[i:i + n] == kw for i in range(len(sentence_words) - n + 1))


def relaxed_entity_match(a: str, b: str) -> bool:
    """Boundary-tolerant match: one word set contains the other."""
    sa, sb = set(a.split()), set(b.split())
    return bool(sa) and bool(sb) and (sa <= sb or sb <= sa)


@dataclass(frozen=True)
class Triple:
    s: str          # normalised subject key
    p: str          # canonical relation name
    o: str          # normalised object key
    st: str | None = None   # declared subject type (canonical) or None
    ot: str | None = None   # declared object type (canonical) or None
    s_text: str = ""
    o_text: str = ""

    @property
    def key(self) -> tuple[str, str, str]:
        return (self.s, self.p, self.o)
