import random
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from klx.common import RELATIONS, ENTITY_TYPES, Triple, is_supported, norm_key, words  # noqa: E402
from klx.extract import normalise_items, parse_response  # noqa: E402
from klx.kg import export_kg, run_sparql_suite, shapes_graph, validate, validate_reference  # noqa: E402
from klx.evaluate import (prf, relaxed_tp, frequency_scores, filter_by_score, filter_supported,
                          calibration)  # noqa: E402


class TestNormalisation(unittest.TestCase):
    def test_keys(self):
        self.assertEqual(norm_key("U.S."), norm_key("U . S ."))
        self.assertEqual(norm_key("The White House"), "white house")
        self.assertTrue(is_supported("white house", words("He visited the White House today")))
        self.assertFalse(is_supported("pentagon", words("He visited the White House today")))

    def test_parse(self):
        ok, items = parse_response('```json\n{"triples": [{"subject":"A","predicate":"Work_For","object":"B",},]}\n```')
        self.assertTrue(ok); self.assertEqual(len(items), 1)
        self.assertFalse(parse_response('{"triples": [')[0])
        self.assertFalse(parse_response("no json here")[0])

    def test_items(self):
        ts, bad, mal = normalise_items([
            {"subject": "Bob", "subject_type": "person", "predicate": "works for", "object": "IBM", "object_type": "Org"},
            {"subject": "Bob", "predicate": "likes", "object": "IBM"},
            {"subject": "", "predicate": "Kill", "object": "x"},
            {"subject": "Bob", "subject_type": "Person", "predicate": "Work_For", "object": "IBM"},
        ])
        self.assertEqual((len(ts), bad, mal), (1, 1, 1))
        self.assertEqual((ts[0].st, ts[0].ot), ("Person", "Organization"))


class TestShacl(unittest.TestCase):
    def test_pyshacl_matches_reference(self):
        rng = random.Random(7)
        ents = ["a", "b", "c", "d", "e"]
        by_sid = {}
        for i in range(60):
            ts = []
            for _ in range(rng.randint(1, 4)):
                p = rng.choice(list(RELATIONS))
                d, r = RELATIONS[p]
                st = d if rng.random() < 0.7 else rng.choice(ENTITY_TYPES + [None])
                ot = r if rng.random() < 0.7 else rng.choice(ENTITY_TYPES + [None])
                s, o = rng.choice(ents), rng.choice(ents)
                ts.append(Triple(s, p, o, st, ot))
            by_sid[f"s{i}"] = list({t.key: t for t in ts}.values())
        k1, v1, _ = validate(by_sid)
        k2, v2 = validate_reference(by_sid)
        a = {(sid, t.key) for sid, t, _ in v1}
        b = {(sid, t.key) for sid, t, _ in v2}
        self.assertEqual(a, b)
        self.assertTrue(len(a) > 0)  # test is not vacuous

    def test_valid_and_invalid(self):
        good = Triple("bob", "Work_For", "ibm", "Person", "Organization")
        bad_range = Triple("bob", "Work_For", "paris", "Person", "Location")
        bad_dom = Triple("ibm", "Kill", "bob", "Organization", "Person")
        kept, viol, _ = validate({"x": [good, bad_range, bad_dom]})
        self.assertEqual([t.key for t in kept["x"]], [good.key])
        self.assertEqual({v[2] for v in viol}, {"range", "domain"})

    def test_export_kg_conforms_with_homonyms(self):
        import tempfile
        from pyshacl import validate as shacl_validate

        t1 = Triple("washington", "Work_For", "congress", "Person", "Organization", "Washington", "Congress")
        t2 = Triple("congress", "OrgBased_In", "washington", "Organization", "Location", "Congress", "Washington")
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "kg.ttl"
            g = export_kg([{"sid": "s1", "triple": t1, "confidence": 0.8},
                           {"sid": "s2", "triple": t2, "confidence": 1.0}], p)
            for inf in ("none", "rdfs"):
                conforms, _, rtxt = shacl_validate(g, shacl_graph=shapes_graph(), inference=inf, advanced=True)
                self.assertTrue(conforms, f"Exported KG failed SHACL ({inf}):\n{rtxt}")
            rep = run_sparql_suite(g)
            self.assertEqual(rep["unique_relation_triples"], 2)
            self.assertEqual(rep["multihop_work_for_org_based_in"]["count"], 1)
            self.assertGreaterEqual(len(rep["schema_org_alignments"]), 5)


class TestMetrics(unittest.TestCase):
    def test_prf(self):
        self.assertEqual(prf(2, 2, 2), (0.5, 0.5, 0.5))
        self.assertEqual(prf(0, 0, 0), (0.0, 0.0, 0.0))

    def test_relaxed(self):
        self.assertEqual(relaxed_tp({("john smith", "Work_For", "ibm")}, {("smith", "Work_For", "ibm")}), 1)
        self.assertEqual(relaxed_tp({("john", "Kill", "ibm")}, {("john", "Work_For", "ibm")}), 0)

    def test_support_filter(self):
        t_ok = Triple("bob", "Work_For", "ibm", "Person", "Organization")
        t_hall = Triple("bob", "Live_In", "u s", "Person", "Location")
        kept = filter_supported({"s": [t_ok, t_hall]}, {"s": words("Bob works at IBM today.")})
        self.assertEqual([t.key for t in kept["s"]], [t_ok.key])

    def test_uncertainty(self):
        t = Triple("a", "Kill", "b", "Person", "Person")
        runs = [{"s": [t]}, {"s": [t]}, {"s": []}, {"s": [t]}, {"s": []}]
        sc = frequency_scores(runs)
        self.assertAlmostEqual(sc["s"][t.key][0], 0.6)
        self.assertEqual(len(filter_by_score(sc, 0.6)["s"]), 1)
        self.assertEqual(len(filter_by_score(sc, 0.8)["s"]), 0)
        cal = calibration(sc, {"s": {t.key}}, 5)
        self.assertAlmostEqual(cal["ece"], 0.4)


if __name__ == "__main__":
    unittest.main()
