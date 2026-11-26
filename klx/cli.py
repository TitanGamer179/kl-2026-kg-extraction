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
from .evaluate import (TAUS, build_bundle, curve, evaluate_bundle, pick_tau, write_outputs)
from .extract import load_run, run_extraction, run_name
from .kg import SPARQL_REL_COUNTS, export_kg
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
    print(f"[{args.split}] zero-shot greedy")
    run_extraction(llm, recs, out / (run_name(args.split, "zero", 0, 0) + ".jsonl"), "zero", 0.0, 0, **kw)
    print(f"[{args.split}] few-shot greedy")
    run_extraction(llm, recs, out / (run_name(args.split, "few", 0, 0) + ".jsonl"), "few", 0.0, 0, **kw)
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
    dev_raw = base / "raw" / (run_name("dev", "few", args.temperature, args.n_samples) + ".jsonl")
    if args.split != "dev" and args.tau is None and dev_raw.exists():
        try:
            bd = _load_bundle("dev", base, args.n_samples, args.temperature, args.limit)
            taus = {"E4": pick_tau(curve(bd["scores_E4"], bd["gold"], n_runs=bd["n_runs"])),
                    "A1": pick_tau(curve(bd["scores_A1"], bd["gold"], n_runs=bd["n_runs"]))}
            lim_note = f", limit={args.limit}" if args.limit else ""
            src = f"tuned on dev (max F1, ties -> higher tau{lim_note})"
        except FileNotFoundError:
            taus = {"E4": 0.6, "A1": 0.6}
            src = "default 0.6 (incomplete dev runs)"
    elif args.tau is None:
        taus = {"E4": 0.6, "A1": 0.6}
        src = "default 0.6 (no dev runs found)" if args.split != "dev" else "default 0.6"
    res = evaluate_bundle(b, taus, src)
    cfg_pred = res["_cfg_pred"]
    write_outputs(res, b, base, args.split)
    # final knowledge graph for E4
    items = []
    for sid, ts in cfg_pred["E4 E3+uncertainty"].items():
        for t in ts:
            items.append({"sid": sid, "triple": t, "confidence": b["scores_E4"][sid][t.key][0]})
    g = export_kg(items, base / f"kg_E4_{args.split}.ttl")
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
    pe.set_defaults(fn=cmd_extract)

    pv = sub.add_parser("evaluate")
    _add_model_args(pv)
    pv.add_argument("--split", default="test", choices=["dev", "test"])
    pv.add_argument("--n-samples", type=int, default=5)
    pv.add_argument("--temperature", type=float, default=0.7)
    pv.add_argument("--tau", type=float, default=None)
    pv.add_argument("--limit", type=int, default=None)
    pv.set_defaults(fn=cmd_evaluate)

    ps = sub.add_parser("smoke")
    ps.add_argument("--tag", default=None)
    ps.set_defaults(fn=cmd_smoke)

    args = ap.parse_args(argv)
    args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
