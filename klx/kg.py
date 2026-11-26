"""RDF graph construction (RDFLib), SHACL validation (pySHACL) and final KG export."""
from __future__ import annotations

import re
import time
from collections import defaultdict
from urllib.parse import quote

from rdflib import RDF, RDFS, Graph, Literal, Namespace, URIRef, XSD
from rdflib.namespace import SH

from .common import (EX_NS, PROP_NAMES, PROP_TO_REL, RELATIONS, SHAPES_FILE, VOCAB_FILE, Triple)

EX = Namespace(EX_NS)
_shapes_cache: Graph | None = None


def shapes_graph() -> Graph:
    global _shapes_cache
    if _shapes_cache is None:
        g = Graph()
        g.parse(SHAPES_FILE, format="turtle")
        _shapes_cache = g
    return _shapes_cache


def _slug(key: str) -> str:
    return quote(key.replace(" ", "_"), safe="_")


def _ent_uri(sid: str, key: str) -> URIRef:
    return EX[f"e/{sid}/{_slug(key)}"]


def build_validation_graph(by_sid: dict[str, list[Triple]]):
    """Sentence-scoped entity URIs so type clashes in one sentence never leak to another.
    Returns (graph, index) where index maps (subject_uri, property_uri, object_uri) -> [Triple]."""
    g = Graph()
    g.bind("ex", EX)
    index: dict[tuple, list[Triple]] = defaultdict(list)
    for sid, ts in by_sid.items():
        for t in ts:
            s, o, p = _ent_uri(sid, t.s), _ent_uri(sid, t.o), EX[PROP_NAMES[t.p]]
            for u, ty in ((s, t.st), (o, t.ot)):
                if ty:
                    g.add((u, RDF.type, EX[ty]))
                    g.add((u, RDF.type, EX.Entity))
            g.add((s, p, o))
            index[(s, p, o)].append(t)
    return g, index


def _domain_shape_props() -> dict[URIRef, URIRef]:
    sg = shapes_graph()
    out = {}
    for shape, _, prop in sg.triples((None, SH.targetSubjectsOf, None)):
        if (shape, SH["class"], None) in sg:
            out[shape] = prop
    return out


def validate(by_sid: dict[str, list[Triple]]):
    """Validate every triple with pySHACL.
    Returns (kept, violations, seconds): kept = sid -> [Triple]; violations = list of (sid, Triple, reason)."""
    from pyshacl import validate as shacl_validate

    t0 = time.time()
    g, index = build_validation_graph(by_sid)
    sid_of = {}
    for sid, ts in by_sid.items():
        for t in ts:
            sid_of[(_ent_uri(sid, t.s), EX[PROP_NAMES[t.p]], _ent_uri(sid, t.o))] = sid
    _, rg, _ = shacl_validate(g, shacl_graph=shapes_graph(), inference="none", abort_on_first=False,
                              meta_shacl=False, advanced=True, debug=False)
    dom = _domain_shape_props()
    bad: dict[tuple, str] = {}          # (s,p,o) -> reason
    clash_nodes: set[URIRef] = set()

    for res in rg.subjects(RDF.type, SH.ValidationResult):
        comp = rg.value(res, SH.sourceConstraintComponent)
        focus = rg.value(res, SH.focusNode)
        path = rg.value(res, SH.resultPath)
        value = rg.value(res, SH.value)
        shape = rg.value(res, SH.sourceShape)
        if comp == SH.ClassConstraintComponent:
            if path is not None and value is not None:
                bad[(focus, path, value)] = "range"
            elif shape in dom:
                for (s, p, o) in index:
                    if s == focus and p == dom[shape]:
                        bad.setdefault((s, p, o), "domain")
        elif comp == SH.SPARQLConstraintComponent:
            if shape == EX.NoSelfRelationShape and path is not None and value is not None:
                bad[(focus, path, value)] = "self_relation"
            elif shape == EX.TypeClashShape:
                clash_nodes.add(focus)
    for (s, p, o) in index:
        if s in clash_nodes or o in clash_nodes:
            bad.setdefault((s, p, o), "type_clash")

    kept: dict[str, list[Triple]] = {sid: [] for sid in by_sid}
    viol = []
    for key, ts in index.items():
        sid = sid_of[key]
        for t in ts:
            if key in bad:
                viol.append((sid, t, bad[key]))
            else:
                kept[sid].append(t)
    return kept, viol, time.time() - t0


def validate_reference(by_sid: dict[str, list[Triple]]):
    """Pure-Python re-implementation of the same rules; used in tests to cross-check pySHACL."""
    kept, viol = {}, []
    for sid, ts in by_sid.items():
        types: dict[str, set] = defaultdict(set)
        for t in ts:
            if t.st:
                types[t.s].add(t.st)
            if t.ot:
                types[t.o].add(t.ot)
        clash = {k for k, v in types.items() if len(v) > 1}
        kept[sid] = []
        for t in ts:
            dom, rng = RELATIONS[t.p]
            if t.s in clash or t.o in clash:
                r = "type_clash"
            elif t.s == t.o:
                r = "self_relation"
            elif dom not in types.get(t.s, set()):
                r = "domain"
            elif rng not in types.get(t.o, set()):
                r = "range"
            else:
                r = None
            if r:
                viol.append((sid, t, r))
            else:
                kept[sid].append(t)
    return kept, viol


def export_kg(items: list[dict], path, with_provenance: bool = True) -> Graph:
    """items: dicts with sid, triple (Triple), confidence (float|None).
    Global entity URIs are disambiguated by (type, slug) so cross-sentence homonyms
    (e.g. 'Washington' Person vs Location) never cause type clashes or break SHACL."""
    g = Graph()
    g.bind("ex", EX)
    g.parse(VOCAB_FILE, format="turtle")
    labels: dict[tuple[str, str], str] = {}
    ent_uris: dict[tuple[str, str], URIRef] = {}

    def _global_ent(key: str, ty: str | None, txt: str) -> URIRef:
        t_lbl = ty or "Untyped"
        ek = (t_lbl, key)
        if ek not in ent_uris:
            u = EX[f"entity/{t_lbl}/{_slug(key)}"]
            ent_uris[ek] = u
            labels[ek] = txt or key
            if ty:
                g.add((u, RDF.type, EX[ty]))
            g.add((u, RDF.type, EX.Entity))
            g.add((u, RDFS.label, Literal(labels[ek])))
        return ent_uris[ek]

    for i, it in enumerate(items):
        t: Triple = it["triple"]
        dom, rng = RELATIONS[t.p]
        st = t.st or dom
        ot = t.ot or rng
        s = _global_ent(t.s, st, t.s_text)
        o = _global_ent(t.o, ot, t.o_text)
        p = EX[PROP_NAMES[t.p]]
        g.add((s, p, o))
        if with_provenance:
            st_node = URIRef(f"{EX_NS}stmt/{i}")
            g.add((st_node, RDF.type, RDF.Statement))
            g.add((st_node, RDF.subject, s))
            g.add((st_node, RDF.predicate, p))
            g.add((st_node, RDF.object, o))
            g.add((st_node, EX.sourceSentence, Literal(it["sid"])))
            if it.get("confidence") is not None:
                g.add((st_node, EX.confidence, Literal(float(it["confidence"]), datatype=XSD.decimal)))
    path.parent.mkdir(parents=True, exist_ok=True)
    g.serialize(destination=str(path), format="turtle")
    return g


SPARQL_REL_COUNTS = """
PREFIX ex: <http://example.org/kl#>
SELECT ?p (COUNT(*) AS ?n) WHERE { ?s ?p ?o . FILTER(STRSTARTS(STR(?p), "http://example.org/kl#") &&
  ?p IN (ex:workFor, ex:kill, ex:orgBasedIn, ex:liveIn, ex:locatedIn)) } GROUP BY ?p ORDER BY DESC(?n)
"""
