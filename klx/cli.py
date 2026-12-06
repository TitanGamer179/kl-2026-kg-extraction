"""Command line entry point:  python -m klx <command> [options]

  prepare                      convert raw CoNLL04 -> data/processed/*.jsonl
  extract  --split S           run zero-shot, few-shot and the sampled few-shot passes (cached, resumable)
  evaluate --split test        build E1-E4 + ablations, metrics, tables, figures, error analysis, KG
  smoke                        full pipeline with the MOCK model (pipeline test only, never report)
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .common import RESULTS
from . import data as D
from .evaluate import (TAUS, bootstrap_f1, build_bundle, curve, evaluate_bundle, gold_sets, keyset,
                       output_stats, paired_bootstrap_diff, pick_tau, score_predictions, unsupported_rate,
                       write_outputs)
from .extract import load_run, run_extraction, run_name
from .kg import SPARQL_REL_COUNTS, export_kg, run_sparql_suite, validate
from .llm import make_llm


def _add_model_args(p):
    p.add_argument("--backend", default="ollama", choices=["ollama", "openai", "mock"])
    p.add_argument("--model", default="mistral:7b-instruct")
    p.add_argument("--base-url", default=None, help="for --backend openai")
    p.add_argument("--host", default=None, help="for --backend ollama")
    p.add_argument("--json-mode", action="store_true", help="constrain output to JSON (off by default)")
    p.add_argument("--tag", default=None, help="results sub-folder (default: model name)")


def _paths(args, llm):
    tag = args.tag or llm.name
    return RESULTS / tag


def cmd_prepare(args):
    stats = D.prepare()
    print(json.dumps(stats, indent=2))


def cmd_extract(args):
    llm = make_llm(args.backend, args.model, json_mode=args.json_mode, base_url=args.base_url, host=args.host)
    out = _paths(args, llm) / "raw"
    recs = D.load(args.split)
    if args.limit:
        recs = recs[: args.limit]
    selector = D.ExampleSelector(D.load("train"), k=args.k, mode=args.shots)
    kw = dict(selector=selector, signature_in_prompt=args.signature, workers=args.workers)
    passes = getattr(args, "passes", "all")
    if passes in ("all", "greedy", "zero-greedy"):
        print(f"[{args.split}] zero-shot greedy")
        run_extraction(llm, recs, out / (run_name(args.split, "zero", 0, 0) + ".jsonl"), "zero", 0.0, 0, **kw)
    if passes in ("all", "greedy", "few-greedy"):
        print(f"[{args.split}] few-shot greedy")
        run_extraction(llm, recs, out / (run_name(args.split, "few", 0, 0) + ".jsonl"), "few", 0.0, 0, **kw)
    if passes == "all":
        for i in range(1, args.n_samples + 1):
            print(f"[{args.split}] few-shot sample {i}/{args.n_samples} (T={args.temperature})")
            run_extraction(llm, recs, out / (run_name(args.split, "few", args.temperature, i) + ".jsonl"),
                           "few", args.temperature, i, **kw)


def _load_bundle(split, base: Path, n_samples, temperature, limit=None):
    recs = D.load(split)
    if limit:
        recs = recs[:limit]
    raw = base / "raw"
    zero = load_run(raw / (run_name(split, "zero", 0, 0) + ".jsonl"), recs)
    few = load_run(raw / (run_name(split, "few", 0, 0) + ".jsonl"), recs)
    samples = [load_run(raw / (run_name(split, "few", temperature, i) + ".jsonl"), recs)
               for i in range(1, n_samples + 1)]
    return build_bundle(recs, zero, few, samples)


def cmd_evaluate(args):
    llm = make_llm(args.backend, args.model, json_mode=args.json_mode, base_url=args.base_url, host=args.host)
    base = _paths(args, llm)
    if llm.name == "mock":
        print("!!! MOCK MODEL: pipeline smoke test only. These numbers are NOT experimental results. !!!")
    b = _load_bundle(args.split, base, args.n_samples, args.temperature, args.limit)
    taus, src = {"E4": args.tau, "A1": args.tau}, "fixed (--tau)"
    bd = None
    dev_raw = base / "raw" / (run_name("dev", "few", args.temperature, args.n_samples) + ".jsonl")
    if args.split != "dev" and args.tau is None and dev_raw.exists():
        try:
            bd = _load_bundle("dev", base, args.n_samples, args.temperature, args.limit)
            taus = {"E4": pick_tau(curve(bd["scores_E4"], bd["gold"], n_runs=bd["n_runs"])),
                    "A1": pick_tau(curve(bd["scores_A1"], bd["gold"], n_runs=bd["n_runs"]))}
            lim_note = f", limit={args.limit}" if args.limit else ""
            src = f"tuned on dev (max F1, ties -> higher tau{lim_note})"
        except FileNotFoundError:
            bd = None
            taus = {"E4": 0.6, "A1": 0.6}
            src = "default 0.6 (incomplete dev runs)"
    elif args.tau is None:
        taus = {"E4": 0.6, "A1": 0.6}
        src = "default 0.6 (no dev runs found)" if args.split != "dev" else "default 0.6"
    res = evaluate_bundle(b, taus, src, b_dev=bd)
    cfg_pred = res["_cfg_pred"]
    write_outputs(res, b, base, args.split)
    # final knowledge graph for E4
    items = []
    for sid, ts in cfg_pred["E4 E3+uncertainty"].items():
        for t in ts:
            items.append({"sid": sid, "triple": t, "confidence": b["scores_E4"][sid][t.key][0]})
    g = export_kg(items, base / f"kg_E4_{args.split}.ttl")
    sparql_report = run_sparql_suite(g)
    (base / f"kg_E4_{args.split}_sparql_report.json").write_text(
        json.dumps(sparql_report, indent=2, ensure_ascii=False), encoding="utf-8")
    with open(base / f"kg_E4_{args.split}_sparql.txt", "w", encoding="utf-8") as f:
        for row in g.query(SPARQL_REL_COUNTS):
            f.write(f"{str(row[0]).split('#')[-1]}\t{row[1]}\n")
    print(f"tau: {taus} ({src})")
    cols = ("precision", "recall", "f1")
    for n in cfg_pred:
        r = res[n]
        print(f"{n:34s} P={r['precision']:.3f} R={r['recall']:.3f} F1={r['f1']:.3f} "
              f"[{r['f1_ci95'][0]:.3f},{r['f1_ci95'][1]:.3f}] unsupp={r['unsupported_rate']:.3f}")
    print("outputs ->", base)


def cmd_ablate(args):
    """Compare greedy prompt ablations (e.g. --signature, --shots fixed) against main tag."""
    import csv
    from collections import Counter
    from .common import words

    recs = D.load(args.split)
    gold = gold_sets(recs)
    sw = {r["id"]: words(r["text"]) for r in recs}
    base_dir = RESULTS / args.base_tag
    abl_dir = RESULTS / args.ablation_tag

    def _eval_one(run_path: Path):
        runs = load_run(run_path, recs)
        raw_t = {s: o.triples for s, o in runs.items()}
        kept_t, viol, shacl_s = validate(raw_t)
        st = output_stats(runs)
        r_raw = score_predictions(keyset(raw_t), gold)
        ps_raw = r_raw.pop("_per_sent")
        r_raw["f1_ci95"] = list(bootstrap_f1(ps_raw))
        r_raw["unsupported_rate"] = unsupported_rate(raw_t, sw)
        n_raw = sum(len(v) for v in raw_t.values())
        r_raw["shacl_violation_rate"] = len(viol) / n_raw if n_raw else 0.0
        r_raw["violation_reasons"] = dict(Counter(v[2] for v in viol))
        r_raw["invalid_output_rate"] = st["invalid_output_rate"]
        r_raw["bad_predicate_rate"] = st["bad_predicate_rate"]
        r_raw["llm_seconds"] = st["llm_seconds"]

        r_sh = score_predictions(keyset(kept_t), gold)
        ps_sh = r_sh.pop("_per_sent")
        r_sh["f1_ci95"] = list(bootstrap_f1(ps_sh))
        r_sh["unsupported_rate"] = unsupported_rate(kept_t, sw)
        r_sh["shacl_seconds"] = shacl_s
        return (r_raw, ps_raw), (r_sh, ps_sh)

    out = {"split": args.split, "base_tag": args.base_tag, "ablation_tag": args.ablation_tag,
           "configs": {}, "paired_f1_diff": {}}
    for mode, label in (("zero", "E1 zero"), ("few", "E2 few")):
        bp = base_dir / "raw" / (run_name(args.split, mode, 0, 0) + ".jsonl")
        ap = abl_dir / "raw" / (run_name(args.split, mode, 0, 0) + ".jsonl")
        if not (bp.exists() and ap.exists()):
            continue
        (b_raw, b_ps_raw), (b_sh, b_ps_sh) = _eval_one(bp)
        (a_raw, a_ps_raw), (a_sh, a_ps_sh) = _eval_one(ap)
        out["configs"][f"base {label}"] = b_raw
        out["configs"][f"base {label}+SHACL"] = b_sh
        out["configs"][f"{args.label} {label}"] = a_raw
        out["configs"][f"{args.label} {label}+SHACL"] = a_sh
        for k, p1, p2 in (
            (f"{args.label} {label} - base {label}", a_ps_raw, b_ps_raw),
            (f"{args.label} {label}+SHACL - base {label}+SHACL", a_ps_sh, b_ps_sh),
            (f"{args.label} {label}+SHACL - {args.label} {label}", a_ps_sh, a_ps_raw),
        ):
            m, lo, hi = paired_bootstrap_diff(p1, p2)
            out["paired_f1_diff"][k] = {"mean": m, "ci95": [lo, hi]}

    out_path = abl_dir / f"ablation_{args.split}.json"
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    with open(abl_dir / f"ablation_{args.split}.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["config", "P", "R", "F1", "CI_lo", "CI_hi", "relaxed_F1", "unsupp", "viol_rate", "bad_pred"])
        for n, r in out["configs"].items():
            w.writerow([n, f"{r['precision']:.3f}", f"{r['recall']:.3f}", f"{r['f1']:.3f}",
                        f"{r['f1_ci95'][0]:.3f}", f"{r['f1_ci95'][1]:.3f}", f"{r['relaxed_f1']:.3f}",
                        f"{r['unsupported_rate']:.3f}",
                        "" if "shacl_violation_rate" not in r else f"{r['shacl_violation_rate']:.3f}",
                        "" if "bad_predicate_rate" not in r else f"{r['bad_predicate_rate']:.3f}"])
    for n, r in out["configs"].items():
        vr = f" viol={r['shacl_violation_rate']:.3f}" if "shacl_violation_rate" in r else ""
        bp_s = f" badPred={r['bad_predicate_rate']:.3f}" if "bad_predicate_rate" in r else ""
        print(f"{n:30s} P={r['precision']:.3f} R={r['recall']:.3f} F1={r['f1']:.3f} "
              f"[{r['f1_ci95'][0]:.3f},{r['f1_ci95'][1]:.3f}] unsupp={r['unsupported_rate']:.3f}{vr}{bp_s}")
    for k, v in out["paired_f1_diff"].items():
        print(f"  diff {k}: {v['mean']:+.3f} [{v['ci95'][0]:+.3f}, {v['ci95'][1]:+.3f}]")


def cmd_smoke(args):
    args.backend, args.model = "mock", "mock"
    args.tag = args.tag or "mock_smoke"
    args.json_mode, args.base_url, args.host = False, None, None
    args.k, args.shots, args.signature, args.workers = 8, "knn", False, 4
    args.temperature, args.n_samples, args.limit, args.tau = 0.7, 5, None, None
    for split in ("dev", "test"):
        args.split = split
        cmd_extract(args)
    args.split = "test"
    cmd_evaluate(args)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="klx")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("prepare").set_defaults(fn=cmd_prepare)

    pe = sub.add_parser("extract")
    _add_model_args(pe)
    pe.add_argument("--split", default="test", choices=["train", "dev", "test"])
    pe.add_argument("--limit", type=int, default=None, help="first N sentences (debug)")
    pe.add_argument("--k", type=int, default=8, help="few-shot examples")
    pe.add_argument("--shots", default="knn", choices=["knn", "fixed"])
    pe.add_argument("--signature", action="store_true", help="put type constraints in the prompt")
    pe.add_argument("--n-samples", type=int, default=5)
    pe.add_argument("--temperature", type=float, default=0.7)
    pe.add_argument("--workers", type=int, default=2)
    pe.add_argument("--passes", default="all", choices=["all", "greedy", "zero-greedy", "few-greedy"],
                    help="subset of passes to run (greedy = zero+few T=0 only)")
    pe.set_defaults(fn=cmd_extract)

    pv = sub.add_parser("evaluate")
    _add_model_args(pv)
    pv.add_argument("--split", default="test", choices=["dev", "test"])
    pv.add_argument("--n-samples", type=int, default=5)
    pv.add_argument("--temperature", type=float, default=0.7)
    pv.add_argument("--tau", type=float, default=None)
    pv.add_argument("--limit", type=int, default=None)
    pv.set_defaults(fn=cmd_evaluate)

    pa = sub.add_parser("ablate")
    pa.add_argument("--split", default="test", choices=["dev", "test"])
    pa.add_argument("--base-tag", required=True)
    pa.add_argument("--ablation-tag", required=True)
    pa.add_argument("--label", default="abl")
    pa.set_defaults(fn=cmd_ablate)

    ps = sub.add_parser("smoke")
    ps.add_argument("--tag", default=None)
    ps.set_defaults(fn=cmd_smoke)

    args = ap.parse_args(argv)
    args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
