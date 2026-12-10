"""Metrics, experiment configurations E1-E4 (+ablations), uncertainty scoring, calibration, error analysis."""
from __future__ import annotations

import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from .common import Triple, is_supported, relaxed_entity_match, words
from .extract import RunOutput
from .kg import validate

TAUS = [0.2, 0.4, 0.6, 0.8, 1.0]


# ----------------------------------------------------------------------------- basic metrics
def prf(tp: int, fp: int, fn: int) -> tuple[float, float, float]:
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return p, r, f


def relaxed_tp(pred: set, gold: set) -> int:
    used, tp = set(), 0
    for (s, p, o) in pred:
        for g in gold:
            if g in used or g[1] != p:
                continue
            if relaxed_entity_match(s, g[0]) and relaxed_entity_match(o, g[2]):
                used.add(g)
                tp += 1
                break
    return tp


def gold_sets(records: list[dict]) -> dict[str, set]:
    return {r["id"]: {tuple(g["key"]) for g in r["gold"]} for r in records}


def score_predictions(pred: dict[str, set], gold: dict[str, set]) -> dict:
    sids = list(gold)
    per_sent = np.zeros((len(sids), 3), dtype=int)
    rel = defaultdict(lambda: [0, 0, 0])
    rtp = 0
    for i, sid in enumerate(sids):
        pr, gd = pred.get(sid, set()), gold[sid]
        tp = len(pr & gd)
        per_sent[i] = (tp, len(pr) - tp, len(gd) - tp)
        rtp += relaxed_tp(pr, gd)
        for t in pr:
            rel[t[1]][0 if t in gd else 1] += 1
        for t in gd - pr:
            rel[t[1]][2] += 1
    tp, fp, fn = per_sent.sum(axis=0)
    p, r, f = prf(int(tp), int(fp), int(fn))
    npred, ngold = int(tp + fp), int(tp + fn)
    rp, rr, rf = prf(rtp, npred - rtp, ngold - rtp)
    return {"precision": p, "recall": r, "f1": f, "tp": int(tp), "fp": int(fp), "fn": int(fn),
            "n_pred": npred, "n_gold": ngold,
            "relaxed_precision": rp, "relaxed_recall": rr, "relaxed_f1": rf,
            "per_relation": {k: dict(zip(("precision", "recall", "f1"), prf(*v))) | {"support": v[0] + v[2]}
                             for k, v in sorted(rel.items())},
            "_per_sent": per_sent}


def bootstrap_f1(per_sent: np.ndarray, B: int = 1000, seed: int = 0):
    rng = np.random.default_rng(seed)
    n = len(per_sent)
    fs = np.empty(B)
    for b in range(B):
        c = per_sent[rng.integers(0, n, n)].sum(axis=0)
        fs[b] = prf(*map(int, c))[2]
    return float(np.percentile(fs, 2.5)), float(np.percentile(fs, 97.5))


def paired_bootstrap_diff(a: np.ndarray, b: np.ndarray, B: int = 1000, seed: int = 0):
    rng = np.random.default_rng(seed)
    n = len(a)
    d = np.empty(B)
    for i in range(B):
        idx = rng.integers(0, n, n)
        d[i] = prf(*map(int, a[idx].sum(axis=0)))[2] - prf(*map(int, b[idx].sum(axis=0)))[2]
    return float(d.mean()), float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))


def keyset(by_sid: dict[str, list[Triple]]) -> dict[str, set]:
    return {sid: {t.key for t in ts} for sid, ts in by_sid.items()}


# ----------------------------------------------------------------------------- uncertainty
def frequency_scores(runs: list[dict[str, list[Triple]]]) -> dict[str, dict[tuple, tuple[float, Triple]]]:
    """score = fraction of the n sampled runs that contain the normalised triple."""
    n = len(runs)
    out: dict[str, dict[tuple, list]] = defaultdict(dict)
    for run in runs:
        for sid, ts in run.items():
            for t in ts:
                if t.key in out[sid]:
                    out[sid][t.key][0] += 1
                else:
                    out[sid][t.key] = [1, t]
    return {sid: {k: (c / n, t) for k, (c, t) in d.items()} for sid, d in out.items()}


def filter_by_score(scores, tau: float) -> dict[str, list[Triple]]:
    return {sid: [t for (sc, t) in d.values() if sc >= tau - 1e-9] for sid, d in scores.items()}


def calibration(scores, gold: dict[str, set], n_runs: int) -> dict:
    conf, corr = [], []
    for sid, d in scores.items():
        for k, (sc, _) in d.items():
            conf.append(sc)
            corr.append(1 if k in gold.get(sid, set()) else 0)
    conf, corr = np.array(conf), np.array(corr)
    if len(conf) == 0:
        return {"ece": None, "auroc": None, "bins": [], "n": 0}
    levels = np.round(conf * n_runs).astype(int)
    bins, ece = [], 0.0
    for lv in sorted(set(levels)):
        m = levels == lv
        acc, c = float(corr[m].mean()), float(conf[m].mean())
        bins.append({"score": lv / n_runs, "n": int(m.sum()), "accuracy": acc, "mean_conf": c})
        ece += m.sum() / len(conf) * abs(acc - c)
    auroc = None
    if 0 < corr.sum() < len(corr):
        from sklearn.metrics import roc_auc_score
        auroc = float(roc_auc_score(corr, conf))
    return {"ece": float(ece), "auroc": auroc, "bins": bins, "n": int(len(conf))}


# ----------------------------------------------------------------------------- diagnostics
def output_stats(runs: dict[str, RunOutput]) -> dict:
    n = len(runs)
    raw = sum(r.n_raw for r in runs.values())
    return {"invalid_output_rate": sum(not r.valid_json for r in runs.values()) / n,
            "bad_predicate_rate": (sum(r.n_bad_predicate for r in runs.values()) / raw) if raw else 0.0,
            "malformed_item_rate": (sum(r.n_malformed for r in runs.values()) / raw) if raw else 0.0,
            "n_triples": sum(len(r.triples) for r in runs.values()),
            "prompt_tokens": sum(r.prompt_tokens for r in runs.values()),
            "completion_tokens": sum(r.completion_tokens for r in runs.values()),
            "llm_seconds": sum(r.seconds for r in runs.values())}


def unsupported_rate(by_sid: dict[str, list[Triple]], sent_words: dict[str, list[str]]) -> float:
    tot = bad = 0
    for sid, ts in by_sid.items():
        for t in ts:
            tot += 1
            if not (is_supported(t.s, sent_words[sid]) and is_supported(t.o, sent_words[sid])):
                bad += 1
    return bad / tot if tot else 0.0


def filter_supported(by_sid: dict[str, list[Triple]], sent_words: dict[str, list[str]]) -> dict[str, list[Triple]]:
    """Deterministic lexical-grounding filter: keep only triples whose subject and object
    appear contiguously in the source sentence."""
    return {
        sid: [t for t in ts if is_supported(t.s, sent_words[sid]) and is_supported(t.o, sent_words[sid])]
        for sid, ts in by_sid.items()
    }


def sample_sensitivity(b: dict, b_dev: dict | None = None) -> list[dict]:
    """Evaluate E4 and A1 across sample budgets M = 1..n_runs using cached stochastic samples."""
    rows = []
    n_max = b["n_runs"]
    gold = b["gold"]
    ss = [output_stats(r) for r in b["sample_out"]]
    for m in range(1, n_max + 1):
        sc_e4 = frequency_scores(b["samples_valid"][:m])
        sc_a1 = frequency_scores(b["samples_raw"][:m])
        if b_dev is not None:
            dev_e4 = frequency_scores(b_dev["samples_valid"][:m])
            dev_a1 = frequency_scores(b_dev["samples_raw"][:m])
            tau_e4 = pick_tau(curve(dev_e4, b_dev["gold"], n_runs=m))
            tau_a1 = pick_tau(curve(dev_a1, b_dev["gold"], n_runs=m))
        else:
            tau_e4 = pick_tau(curve(sc_e4, gold, n_runs=m))
            tau_a1 = pick_tau(curve(sc_a1, gold, n_runs=m))
        r_e4 = score_predictions(keyset(filter_by_score(sc_e4, tau_e4)), gold)
        r_a1 = score_predictions(keyset(filter_by_score(sc_a1, tau_a1)), gold)
        cal_e4 = calibration(sc_e4, gold, m)
        cal_a1 = calibration(sc_a1, gold, m)
        rows.append({
            "M": m,
            "tau_E4": tau_e4,
            "E4_P": r_e4["precision"], "E4_R": r_e4["recall"], "E4_F1": r_e4["f1"],
            "E4_ECE": cal_e4["ece"], "E4_AUROC": cal_e4["auroc"],
            "tau_A1": tau_a1,
            "A1_P": r_a1["precision"], "A1_R": r_a1["recall"], "A1_F1": r_a1["f1"],
            "A1_ECE": cal_a1["ece"], "A1_AUROC": cal_a1["auroc"],
            "llm_seconds": sum(s["llm_seconds"] for s in ss[:m]),
            "completion_tokens": sum(s["completion_tokens"] for s in ss[:m]),
        })
    return rows


def categorize_fp(t: Triple, gold: set, sent_w: list[str]) -> str:
    if not (is_supported(t.s, sent_w) and is_supported(t.o, sent_w)):
        return "unsupported_entity"
    if (t.o, t.p, t.s) in gold:
        return "wrong_direction"
    if any(g[0] == t.s and g[2] == t.o for g in gold):
        return "wrong_relation"
    if any(g[1] == t.p and relaxed_entity_match(t.s, g[0]) and relaxed_entity_match(t.o, g[2]) for g in gold):
        return "boundary_error"
    return "spurious_relation"


def error_rows(name: str, pred: dict[str, list[Triple]], records: list[dict], gold: dict[str, set]):
    rows = []
    for r in records:
        sid, sw = r["id"], words(r["text"])
        pk = {t.key for t in pred.get(sid, [])}
        for t in pred.get(sid, []):
            if t.key not in gold[sid]:
                rows.append([name, sid, "FP", categorize_fp(t, gold[sid], sw), t.s, t.p, t.o, r["text"]])
        for g in gold[sid] - pk:
            rows.append([name, sid, "FN", "missed", g[0], g[1], g[2], r["text"]])
    return rows


# ----------------------------------------------------------------------------- full experiment bundle
def build_bundle(records: list[dict], zero: dict[str, RunOutput], few: dict[str, RunOutput],
                 samples: list[dict[str, RunOutput]]) -> dict:
    """Computes every intermediate object needed for E1-E4 and ablations on one split."""
    sent_words = {r["id"]: words(r["text"]) for r in records}
    z = {s: o.triples for s, o in zero.items()}
    f = {s: o.triples for s, o in few.items()}
    b: dict = {"records": records, "sent_words": sent_words, "gold": gold_sets(records),
               "zero_out": zero, "few_out": few, "sample_out": samples}
    b["E1"] = z
    b["E2"] = f
    b["E1+SHACL"], v1, t1 = validate(z)
    b["E3"], v3, t3 = validate(f)
    b["viol_zero"], b["viol_few"] = v1, v3
    b["shacl_seconds"] = {"zero": t1, "few": t3}
    sam_raw = [{s: o.triples for s, o in run.items()} for run in samples]
    sam_val, sam_viol, sam_t = [], [], 0.0
    for run in sam_raw:
        k, v, t = validate(run)
        sam_val.append(k); sam_viol.append(v); sam_t += t
    b["samples_raw"], b["samples_valid"], b["viol_samples"], b["shacl_seconds"]["samples"] = \
        sam_raw, sam_val, sam_viol, sam_t
    b["scores_E4"] = frequency_scores(sam_val)      # SHACL-validated runs, frequency over all n runs
    b["scores_A1"] = frequency_scores(sam_raw)      # ablation: uncertainty only, no SHACL
    b["n_runs"] = len(samples)
    return b


def taus_for(n_runs: int) -> list[float]:
    return [round(i / n_runs, 6) for i in range(1, n_runs + 1)] if n_runs > 0 else list(TAUS)


def curve(scores, gold, taus=None, n_runs: int | None = None) -> list[dict]:
    if taus is None:
        taus = taus_for(n_runs) if n_runs else TAUS
    rows = []
    for tau in taus:
        res = score_predictions(keyset(filter_by_score(scores, tau)), gold)
        rows.append({"tau": tau, **{k: res[k] for k in ("precision", "recall", "f1", "n_pred")}})
    return rows


def pick_tau(curve_rows: list[dict]) -> float:
    best = max(r["f1"] for r in curve_rows)
    return max(r["tau"] for r in curve_rows if abs(r["f1"] - best) < 1e-12)  # ties -> more conservative


def evaluate_bundle(b: dict, taus: dict, tau_source: str, b_dev: dict | None = None) -> dict:
    """taus = {'E4': float, 'A1': float}: acceptance thresholds (tuned on dev, applied to test)."""
    gold, sw = b["gold"], b["sent_words"]
    e4_pred = filter_by_score(b["scores_E4"], taus["E4"])
    cfg_pred: dict[str, dict[str, list[Triple]]] = {
        "E1 zero-shot": b["E1"], "E1+SHACL (abl.)": b["E1+SHACL"],
        "E2 few-shot": b["E2"], "E3 few-shot+SHACL": b["E3"],
        "A1 few-shot+uncertainty (abl.)": filter_by_score(b["scores_A1"], taus["A1"]),
        "E4 E3+uncertainty": e4_pred,
        "A2 E3+support (abl.)": filter_supported(b["E3"], sw),
        "A3 E4+support (abl.)": filter_supported(e4_pred, sw),
    }
    zs, fs = output_stats(b["zero_out"]), output_stats(b["few_out"])
    ss = [output_stats(r) for r in b["sample_out"]]
    sam_cost = {k: sum(s[k] for s in ss) for k in ("prompt_tokens", "completion_tokens", "llm_seconds")}
    cost = {
        "E1 zero-shot": zs, "E1+SHACL (abl.)": zs, "E2 few-shot": fs, "E3 few-shot+SHACL": fs,
        "A1 few-shot+uncertainty (abl.)": sam_cost,
        "E4 E3+uncertainty": sam_cost,
        "A2 E3+support (abl.)": fs,
        "A3 E4+support (abl.)": sam_cost,
    }
    shacl_s = {"E1+SHACL (abl.)": b["shacl_seconds"]["zero"], "E3 few-shot+SHACL": b["shacl_seconds"]["few"],
               "E4 E3+uncertainty": b["shacl_seconds"]["samples"],
               "A2 E3+support (abl.)": b["shacl_seconds"]["few"],
               "A3 E4+support (abl.)": b["shacl_seconds"]["samples"]}
    raw_for_viol = {"E1 zero-shot": (b["E1"], b["viol_zero"]), "E2 few-shot": (b["E2"], b["viol_few"])}

    results, per_sent = {}, {}
    for name, pred in cfg_pred.items():
        res = score_predictions(keyset(pred), gold)
        ps = res.pop("_per_sent")
        per_sent[name] = ps
        lo, hi = bootstrap_f1(ps)
        res["f1_ci95"] = [lo, hi]
        res["unsupported_rate"] = unsupported_rate(pred, sw)
        res["cost"] = {**cost[name], "shacl_seconds": shacl_s.get(name, 0.0)}
        res["n_triples_per_sentence"] = res["n_pred"] / len(gold)
        results[name] = res
    # raw-output diagnostics (before validation)
    for name, (raw, viol) in raw_for_viol.items():
        n_raw = sum(len(v) for v in raw.values())
        results[name]["shacl_violation_rate"] = len(viol) / n_raw if n_raw else 0.0
        results[name]["sentences_with_violation"] = len({v[0] for v in viol}) / len(gold)
        results[name]["violation_reasons"] = dict(Counter(v[2] for v in viol))
    n_s = sum(len(v) for run in b["samples_raw"] for v in run.values())
    nv = sum(len(v) for v in b["viol_samples"])
    results["E4 E3+uncertainty"]["shacl_violation_rate"] = nv / n_s if n_s else 0.0
    for name in ("E1 zero-shot", "E2 few-shot"):
        results[name]["invalid_output_rate"] = (zs if name.startswith("E1") else fs)["invalid_output_rate"]
        results[name]["bad_predicate_rate"] = (zs if name.startswith("E1") else fs)["bad_predicate_rate"]
    results["sampling_invalid_output_rate"] = float(np.mean([s["invalid_output_rate"] for s in ss]))
    # paired differences
    pairs = [
        ("E2 few-shot", "E1 zero-shot"),
        ("E3 few-shot+SHACL", "E2 few-shot"),
        ("E4 E3+uncertainty", "E3 few-shot+SHACL"),
        ("E4 E3+uncertainty", "A1 few-shot+uncertainty (abl.)"),
        ("A2 E3+support (abl.)", "E3 few-shot+SHACL"),
        ("A3 E4+support (abl.)", "E4 E3+uncertainty"),
    ]
    results["paired_f1_diff"] = {}
    for a, c in pairs:
        m, lo, hi = paired_bootstrap_diff(per_sent[a], per_sent[c])
        results["paired_f1_diff"][f"{a} - {c}"] = {"mean": m, "ci95": [lo, hi]}
    results["calibration_E4"] = calibration(b["scores_E4"], gold, b["n_runs"])
    results["calibration_A1"] = calibration(b["scores_A1"], gold, b["n_runs"])
    results["curve_E4"] = curve(b["scores_E4"], gold, n_runs=b["n_runs"])
    results["curve_A1"] = curve(b["scores_A1"], gold, n_runs=b["n_runs"])
    results["sensitivity_M"] = sample_sensitivity(b, b_dev)
    results["tau"], results["tau_source"] = taus, tau_source
    results["_cfg_pred"] = cfg_pred
    return results


# ----------------------------------------------------------------------------- reporting
def write_outputs(res: dict, b: dict, out_dir: Path, split: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg_pred = res.pop("_cfg_pred")
    (out_dir / f"metrics_{split}.json").write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")

    names = [n for n in cfg_pred]
    with open(out_dir / f"table_main_{split}.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["config", "P", "R", "F1", "F1_CI95_lo", "F1_CI95_hi", "relaxed_F1", "triples/sent",
                    "unsupported", "violation_rate", "invalid_out", "completion_tokens",
                    "llm_seconds", "shacl_seconds", "total_seconds"])
        for n in names:
            r = res[n]
            ls, ss = r["cost"]["llm_seconds"], r["cost"]["shacl_seconds"]
            w.writerow([n, f"{r['precision']:.3f}", f"{r['recall']:.3f}", f"{r['f1']:.3f}",
                        f"{r['f1_ci95'][0]:.3f}", f"{r['f1_ci95'][1]:.3f}", f"{r['relaxed_f1']:.3f}",
                        f"{r['n_triples_per_sentence']:.2f}", f"{r['unsupported_rate']:.3f}",
                        f"{r.get('shacl_violation_rate', float('nan')):.3f}",
                        f"{r.get('invalid_output_rate', float('nan')):.3f}",
                        r["cost"]["completion_tokens"], f"{ls:.1f}", f"{ss:.1f}", f"{ls + ss:.1f}"])
    for key in ("E4", "A1"):
        with open(out_dir / f"curve_{key}_{split}.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["tau", "precision", "recall", "f1", "n_pred"])
            for r in res[f"curve_{key}"]:
                w.writerow([r["tau"], f"{r['precision']:.4f}", f"{r['recall']:.4f}", f"{r['f1']:.4f}", r["n_pred"]])
    rows = []
    for n in ("E2 few-shot", "E3 few-shot+SHACL", "E4 E3+uncertainty", "A2 E3+support (abl.)", "A3 E4+support (abl.)"):
        if n in cfg_pred:
            rows += error_rows(n, cfg_pred[n], b["records"], b["gold"])
    with open(out_dir / f"errors_{split}.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["config", "sid", "kind", "category", "subject", "predicate", "object", "sentence"])
        w.writerows(rows)
    cats = defaultdict(Counter)
    for r in rows:
        cats[r[0]][f"{r[2]}:{r[3]}"] += 1
    (out_dir / f"error_categories_{split}.json").write_text(json.dumps(cats, indent=2), encoding="utf-8")
    if res.get("sensitivity_M"):
        with open(out_dir / f"sensitivity_{split}.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["M", "tau_E4", "E4_P", "E4_R", "E4_F1", "E4_ECE", "E4_AUROC",
                        "tau_A1", "A1_P", "A1_R", "A1_F1", "llm_seconds", "completion_tokens"])
            for r in res["sensitivity_M"]:
                w.writerow([r["M"], r["tau_E4"], f"{r['E4_P']:.4f}", f"{r['E4_R']:.4f}", f"{r['E4_F1']:.4f}",
                            "" if r["E4_ECE"] is None else f"{r['E4_ECE']:.4f}",
                            "" if r["E4_AUROC"] is None else f"{r['E4_AUROC']:.4f}",
                            r["tau_A1"], f"{r['A1_P']:.4f}", f"{r['A1_R']:.4f}", f"{r['A1_F1']:.4f}",
                            f"{r['llm_seconds']:.1f}", r["completion_tokens"]])
    _write_tex(res, names, out_dir / f"table_main_{split}.tex")
    _figures(res, names, cats, out_dir / "figures", split)


def _write_tex(res: dict, names: list[str], path: Path) -> None:
    L = [r"\begin{tabular}{lcccccc}", r"\toprule",
         r"Config. & P & R & F1 [95\% CI] & Unsupp. & Viol. & Triples/sent \\", r"\midrule"]
    for n in names:
        r = res[n]
        viol = r.get("shacl_violation_rate")
        L.append(f"{n.replace('&', '+').replace('_', ' ')} & {r['precision']:.3f} & {r['recall']:.3f} & "
                 f"{r['f1']:.3f} [{r['f1_ci95'][0]:.3f}, {r['f1_ci95'][1]:.3f}] & {r['unsupported_rate']:.3f} & "
                 f"{'--' if viol is None else f'{viol:.3f}'} & {r['n_triples_per_sentence']:.2f} \\\\")
    L += [r"\bottomrule", r"\end{tabular}"]
    path.write_text("\n".join(L), encoding="utf-8")


def _figures(res: dict, names: list[str], cats: dict, fig_dir: Path, split: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig_dir.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(5.4, 4.0))
    for key, style, lab in (("curve_E4", "o-", "E4 (SHACL + limiar)"), ("curve_A1", "s--", "A1 (só limiar)")):
        rows = res[key]
        ax.plot([r["recall"] for r in rows], [r["precision"] for r in rows], style, label=lab, linewidth=1.8)
        for r in rows:
            ax.annotate(f"{r['tau']:.1f}", (r["recall"], r["precision"]), fontsize=8, xytext=(4, 3),
                        textcoords="offset points")
    for n, m in zip(("E1 zero-shot", "E2 few-shot", "E3 few-shot+SHACL"), ("^", "v", "D")):
        ax.scatter(res[n]["recall"], res[n]["precision"], marker=m, s=70, label=n, zorder=5)
    if "A2 E3+support (abl.)" in res:
        ax.scatter(res["A2 E3+support (abl.)"]["recall"], res["A2 E3+support (abl.)"]["precision"],
                   marker="*", s=110, label="A2 E3+suporte", zorder=6)
    ax.set_xlabel("Recall (cobertura)"); ax.set_ylabel("Precision"); ax.grid(alpha=.3); ax.legend(fontsize=7.5)
    ax.set_title(f"Trade-off Precisão–Cobertura ({split})")
    fig.tight_layout(); fig.savefig(fig_dir / f"precision_coverage_{split}.png", dpi=240); plt.close(fig)

    cal = res["calibration_E4"]
    if cal["bins"]:
        fig, ax = plt.subplots(figsize=(4.4, 4.0))
        ax.plot([0, 1], [0, 1], "k:", label="Calibração perfeita")
        ax.plot([b["mean_conf"] for b in cal["bins"]], [b["accuracy"] for b in cal["bins"]],
                "o-", linewidth=1.8, label=f"E4 (ECE={cal['ece']:.3f}, AUROC={cal['auroc'] or 0:.3f})")
        cal_a1 = res.get("calibration_A1", {})
        if cal_a1.get("bins"):
            ax.plot([b["mean_conf"] for b in cal_a1["bins"]], [b["accuracy"] for b in cal_a1["bins"]],
                    "s--", alpha=0.8, label=f"A1 (ECE={cal_a1['ece']:.3f}, AUROC={cal_a1['auroc'] or 0:.3f})")
        for b in cal["bins"]:
            ax.annotate(f"n={b['n']}", (b["mean_conf"], b["accuracy"]), fontsize=7.5, xytext=(4, -10),
                        textcoords="offset points")
        ax.set_xlabel("Score de estabilidade (frequência em 5 amostras)")
        ax.set_ylabel("Fração de triplos corretos")
        ax.set_title(f"Diagrama de Fiabilidade ({split})")
        ax.set_xlim(0, 1.08); ax.set_ylim(0, 1.05); ax.grid(alpha=.3); ax.legend(fontsize=7.5, loc="upper left")
        fig.tight_layout(); fig.savefig(fig_dir / f"reliability_{split}.png", dpi=240); plt.close(fig)

    short_labels = {
        "E1 zero-shot": "E1\nzero",
        "E1+SHACL (abl.)": "E1+\nSHACL",
        "E2 few-shot": "E2\nfew-shot",
        "E3 few-shot+SHACL": "E3\n+SHACL",
        "A1 few-shot+uncertainty (abl.)": "A1\nincert.",
        "E4 E3+uncertainty": "E4\nSHACL+inc.",
        "A2 E3+support (abl.)": "A2\nE3+supp.",
        "A3 E4+support (abl.)": "A3\nE4+supp.",
    }
    fig, ax = plt.subplots(figsize=(7.6, 3.6))
    x = np.arange(len(names)); wd = 0.25
    for i, (m, lab) in enumerate((("precision", "P"), ("recall", "R"), ("f1", "F1"))):
        ax.bar(x + (i - 1) * wd, [res[n][m] for n in names], wd, label=lab)
    ax.set_xticks(x); ax.set_xticklabels([short_labels.get(n, n) for n in names], fontsize=7.5)
    ax.set_ylim(0, 0.9); ax.set_ylabel("Score"); ax.set_title(f"Comparação de configurações ({split})")
    ax.legend(ncol=3); ax.grid(axis="y", alpha=.3)
    fig.tight_layout(); fig.savefig(fig_dir / f"configs_{split}.png", dpi=240); plt.close(fig)

    # Per-relation F1 across main E1-E4
    rels = ["Kill", "Live_In", "Work_For", "OrgBased_In", "Located_In"]
    main_cfgs = [("E1 zero-shot", "E1"), ("E2 few-shot", "E2"), ("E3 few-shot+SHACL", "E3"),
                 ("E4 E3+uncertainty", "E4")]
    fig, ax = plt.subplots(figsize=(6.4, 3.5))
    rx = np.arange(len(rels)); rw = 0.19
    for i, (ck, clab) in enumerate(main_cfgs):
        vals = [res[ck]["per_relation"].get(rel, {}).get("f1", 0.0) for rel in rels]
        ax.bar(rx + (i - 1.5) * rw, vals, rw, label=clab)
    ax.set_xticks(rx); ax.set_xticklabels(rels, fontsize=8.5)
    ax.set_ylim(0, 0.95); ax.set_ylabel("F1 estrito"); ax.set_title(f"F1 por relação ({split})")
    ax.legend(ncol=4, fontsize=8); ax.grid(axis="y", alpha=.3)
    fig.tight_layout(); fig.savefig(fig_dir / f"per_relation_{split}.png", dpi=240); plt.close(fig)

    # Error breakdown across E2, E3, E4, A2
    err_cfgs = [c for c in ("E2 few-shot", "E3 few-shot+SHACL", "E4 E3+uncertainty", "A2 E3+support (abl.)") if c in cats]
    fp_types = [("FP:spurious_relation", "Relação espúria"), ("FP:boundary_error", "Fronteira"),
                ("FP:unsupported_entity", "Não suportado"), ("FP:wrong_relation", "Relação errada"),
                ("FP:wrong_direction", "Direção invertida")]
    if err_cfgs:
        fig, ax = plt.subplots(figsize=(6.2, 3.5))
        ex = np.arange(len(err_cfgs)); bottom = np.zeros(len(err_cfgs))
        for key, lab in fp_types:
            vals = np.array([cats[c].get(key, 0) for c in err_cfgs])
            ax.bar(ex, vals, width=0.52, bottom=bottom, label=lab)
            bottom += vals
        ax.set_xticks(ex); ax.set_xticklabels([short_labels.get(c, c) for c in err_cfgs], fontsize=8)
        ax.set_ylabel("N.º de Falsos Positivos (FP)")
        ax.set_title(f"Decomposição de Falsos Positivos ({split})")
        ax.legend(fontsize=7.5, loc="upper right"); ax.grid(axis="y", alpha=.3)
        fig.tight_layout(); fig.savefig(fig_dir / f"error_breakdown_{split}.png", dpi=240); plt.close(fig)

    # Sample-budget sensitivity M = 1..n
    sens = res.get("sensitivity_M", [])
    if len(sens) >= 2:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.4, 3.2))
        ms = [r["M"] for r in sens]
        ax1.plot(ms, [r["E4_F1"] for r in sens], "o-", label="E4 F1")
        ax1.plot(ms, [r["E4_P"] for r in sens], "s--", label="E4 Precision")
        ax1.plot(ms, [r["E4_R"] for r in sens], "^:", label="E4 Recall")
        ax1.plot(ms, [r["A1_F1"] for r in sens], "d-.", alpha=0.8, label="A1 F1")
        ax1.axhline(res["E3 few-shot+SHACL"]["f1"], color="gray", linestyle=":", linewidth=1.2, label="E3 greedy F1")
        ax1.set_xticks(ms); ax1.set_xlabel("N.º de amostras (M)"); ax1.set_ylabel("Score")
        ax1.set_ylim(0.45, 0.72)
        ax1.set_title("Qualidade vs. amostras"); ax1.grid(alpha=.3); ax1.legend(fontsize=6.8, loc="lower right")

        ax2.plot(ms, [r["E4_AUROC"] if r["E4_AUROC"] is not None else np.nan for r in sens], "o-", label="AUROC (E4)")
        ax2.plot(ms, [r["E4_ECE"] if r["E4_ECE"] is not None else np.nan for r in sens], "s--", label="ECE (E4)")
        ax2.set_xticks(ms); ax2.set_xlabel("N.º de amostras (M)"); ax2.set_ylabel("Métrica de incerteza")
        ax2.set_title("Ranking & Calibração vs. M"); ax2.grid(alpha=.3); ax2.legend(fontsize=7.5)
        fig.tight_layout(); fig.savefig(fig_dir / f"sensitivity_samples_{split}.png", dpi=240); plt.close(fig)
