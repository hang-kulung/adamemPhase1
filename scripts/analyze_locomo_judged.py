#!/usr/bin/env python
"""Judged LoCoMo analysis (CPU only). Reads saved run folders plus judge output; writes new files only.

    python scripts/analyze_locomo_judged.py --root <run_root> [--root <run_root2>] --judge-dir <judge output dir> \
        [--strategies rag episodic mem1] [--out <dir>]

Writes analysis_locomo_judged.txt/.json and questions_merged.csv (default: <judge-dir>/analysis).
Strategy comparisons use only sessions that are EVALUATED for every compared strategy.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
import sys
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path
from typing import Any, Optional

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from evaluator import judge_stats as st  # noqa: E402
from evaluator import locomo_judge as lj  # noqa: E402
from evaluator.date_resolution import resolve_and_compare  # noqa: E402
from evaluator.locomo_metrics import _token_recall  # noqa: E402
from judge_locomo import load_judged  # noqa: E402

CLASSES = ["correct_with_evidence", "correct_without_evidence", "evidence_present_wrong", "evidence_present_abstained",
           "evidence_missing_abstained", "evidence_missing_wrong", "format_failure", "unjudged"]
SENSITIVITY = [("score>=3", lambda s: s >= 3), ("score>=4", lambda s: s >= 4), ("score=5", lambda s: s == 5)]
RUN_CAVEAT = ("RAG and Episodic ran on different GPUs in parallel, so absolute times are only approximately comparable.")


def jload(p: Path, default=None):
    return json.load(open(p, encoding="utf-8")) if p.exists() else default


def mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def f(x, d=2):
    return "n/a" if x is None else f"{x:.{d}f}"


def pct(xs, q):
    xs = sorted(x for x in xs if x is not None)
    return xs[min(len(xs) - 1, math.ceil(q * len(xs)) - 1)] if xs else None


def ci(lo, hi, d=2):
    return "n/a" if lo is None else f"[{lo:.{d}f}-{hi:.{d}f}]"


def table(headers, rows) -> list[str]:
    return [" | ".join(headers)] + [" | ".join(str(c) for c in r) for r in rows]


def age_bucket(frac):
    return "no_evidence" if frac is None else "recent" if frac < 1 / 3 else "middle" if frac < 2 / 3 else "old"


# --------------------------------------------------------------------------- data

def build(roots, judge_dir: Path, strategies):
    runs, excluded = [], []
    for r in roots:
        a, b = lj.discover_runs(r, strategies)
        runs += a
        excluded += b
    have = sorted({r.strategy for r in runs})
    compared = [s for s in strategies if s in have]
    done = {s: {(r.session, r.seed) for r in runs if r.strategy == s} for s in compared}
    scope = set.intersection(*done.values()) if done else set()
    out_of_scope = sorted({k for s in compared for k in done[s]} - scope)
    judged = {r["item_id"]: r for r in load_judged(judge_dir)}
    rows, run_meta = [], []
    for run in runs:
        if (run.session, run.seed) not in scope:
            continue
        d = run.path
        cfg = jload(d / "config.json", {})
        conv = jload(d / "conversation.json", [])
        cmap = {c["turn_id"]: c for c in conv}
        ingest = [c["turn_id"] for c in conv if c["role"] == "ingest"]
        pos = {t: i for i, t in enumerate(ingest)}
        ret = {r["turn_id"]: r for r in jload(d / "retrieval.json", [])}
        writes = jload(d / "writes.json", [])
        timings = {t["turn_id"]: t for t in (jload(d / "timings.json", {}) or {}).get("per_turn", [])}
        date = lj._session_date(cfg)
        n_q = 0
        for e in jload(d / "evaluation.json", {"turn_evals": []})["turn_evals"]:
            if e.get("metric") != "locomo_f1":
                continue
            n_q += 1
            tid, det = e["turn_id"], e.get("details") or {}
            c = cmap.get(tid, {})
            ss = c.get("strategy_specific") or {}
            items = (ret.get(tid) or {}).get("retrieved_items", [])
            gold_ids = lj._as_list(c.get("evidence_turn_ids"))
            ev_pos = [pos[g] for g in gold_ids if g in pos]
            frac = (len(ingest) - 1 - max(ev_pos)) / len(ingest) if ev_pos else None
            rt = e.get("retrieval") or {}
            jr = judged.get(f"locomo|{run.session}|{run.strategy}|{run.seed}|{tid}") or {}
            gold = c.get("expected_answer") if c.get("expected_answer") is not None else det.get("gold_used", "")
            ans = det.get("extracted_answer", "")
            dres = resolve_and_compare(ans, str(gold), date) if det.get("date_gold") else None
            tm = timings.get(tid, {})
            rows.append({
                "strategy": run.strategy, "session": run.session, "seed": run.seed, "turn_id": tid,
                "conv_id": (cfg.get("session_metadata") or {}).get("conv_id"), "category": e.get("category"),
                "question": c.get("observation", ""), "gold": str(gold), "answer": ans,
                "strict": bool(det.get("success")), "lenient": bool(det.get("success_lenient", det.get("success"))),
                "content_hit": bool(det.get("content_hit")), "f1": det.get("f1"), "abstained": bool(det.get("abstained")),
                "date_gold": bool(det.get("date_gold")), "date_status": dres["status"] if dres else None,
                "format_ok": ss.get("format_ok"), "prompt_tokens": ss.get("prompt_tokens"),
                "completion_tokens": ss.get("completion_tokens"), "stray_query_tool": ss.get("tool_call_at_query"),
                "recall": rt.get("recall"), "precision": rt.get("precision"), "mrr": rt.get("mrr"),
                "evidence_ids": gold_ids, "items": items, "age": age_bucket(frac),
                "ret_ms": tm.get("retrieval_latency_ms"), "gen_ms": tm.get("generation_latency_ms"),
                "total_ms": tm.get("total_turn_ms"), "judged": bool(jr),
                "answer_score": jr.get("answer_score") if jr else None, "answer_class": jr.get("answer_class"),
                "fully_resolved": jr.get("fully_resolved"), "answer_reason": jr.get("answer_reason"),
                "skip_reason": jr.get("skip_reason"), "ctx_score": jr.get("ctx_score") if jr else None,
                "ctx_class": jr.get("ctx_class"), "ctx_supporting_ids": jr.get("ctx_supporting_ids", []),
                "ctx_reason": jr.get("ctx_reason"), "ctx_truncated": jr.get("ctx_truncated"),
                "parse_status": jr.get("parse_status", {})})
        wr_ing = [w for w in writes if not str(w["memory_id"]).startswith("refl_")]
        refl = [w for w in writes if str(w["memory_id"]).startswith("refl_")]
        refl_turns = {w["turn_id"] for w in refl}
        ing_t = [timings[t] for t in ingest if t in timings]
        sp = [w.get("strategy_specific") or {} for w in writes]
        run_meta.append({
            "strategy": run.strategy, "session": run.session, "seed": run.seed, "n_ingest": len(ingest), "n_query": n_q,
            "n_writes": len(writes), "n_reflections": len(refl), "ingest_ms": [t.get("write_latency_ms") for t in ing_t
                                                                               if t["turn_id"] not in refl_turns],
            "reflection_turn_ms": [t.get("write_latency_ms") for t in ing_t if t["turn_id"] in refl_turns],
            "importance": [float(s["importance"]) for w, s in zip(writes, sp) if
                           not str(w["memory_id"]).startswith("refl_") and s.get("importance") is not None],
            "importance_by_turn": {s.get("source_turn_id"): float(s["importance"]) for w, s in zip(writes, sp)
                                   if not str(w["memory_id"]).startswith("refl_") and s.get("importance") is not None},
            "state_tokens": [s.get("state_token_count") for s in sp if s.get("state_token_count") is not None],
            "format_ok_writes": [s.get("format_ok", s.get("state_updated")) for s in sp if
                                 s.get("format_ok", s.get("state_updated")) is not None],
            "stray_ingest_tool": sum(bool(s.get("stray_tool_call_ingest")) for s in sp),
            "llm_calls": n_q + (len(refl) if run.strategy == "episodic" else len(ingest) if run.strategy == "mem1" else 0),
            "gold_union": sorted({g for r in rows if r["session"] == run.session and r["strategy"] == run.strategy
                                  for g in r["evidence_ids"]}), "ingest_ids": ingest,
            "importance_rule": (cfg.get("_episodic_importance") or {}).get("rule_name"),
            "importance_sha": (cfg.get("_episodic_importance") or {}).get("rule_sha256")})
    return rows, run_meta, compared, excluded, out_of_scope, judged


# --------------------------------------------------------------------------- classification

def evidence_levels(r) -> dict[str, Any]:
    gold = set(r["evidence_ids"])
    raw = refl = False
    for it in r["items"]:
        hit = bool(set(it.get("source_turn_ids") or []) & gold)
        if it.get("is_reflection") in (True, "True"):
            refl |= hit
        else:
            raw |= hit
    return {"raw": raw, "reflection_only": refl and not raw, "none": not (raw or refl)}


def classify(r) -> str:
    if r["format_ok"] is False:
        return "format_failure"
    if r["answer_score"] is None or r["ctx_score"] is None:
        return "unjudged"
    present = r["ctx_class"] == "answerable"
    if r["skip_reason"] == "abstain" or r["abstained"]:
        return "evidence_present_abstained" if present else "evidence_missing_abstained"
    if r["answer_class"] == "correct":
        return "correct_with_evidence" if present else "correct_without_evidence"
    return "evidence_present_wrong" if present else "evidence_missing_wrong"


def rate_line(vals, clusters):
    k, n = sum(vals), len(vals)
    wl, wh = st.wilson(k, n)
    bl, bh = st.cluster_bootstrap(clusters)
    return f"{f(k / n if n else None)} (n={n}) wilson {ci(wl, wh)} boot {ci(bl, bh)}"


def clusters_of(rs, fn):
    c = defaultdict(list)
    for r in rs:
        v = fn(r)
        if v is not None:
            c[r["session"]].append(v)
    return c


# --------------------------------------------------------------------------- report

def analyze(rows, run_meta, compared, excluded, out_of_scope, judge_info, requested, topn):
    by = {s: [r for r in rows if r["strategy"] == s] for s in compared}
    out: list[str] = []
    p = out.append
    res: dict[str, Any] = {}
    na = [s for s in requested if s not in compared]
    sessions = sorted({r["session"] for r in rows})

    rules = {(m["importance_rule"], m["importance_sha"]) for m in run_meta if m["strategy"] == "episodic"}
    p("== LoCoMo judged analysis ==")
    p(f"judge: {judge_info.get('judge_model')} revision={judge_info.get('model_revision')} "
      f"quant={judge_info.get('quantization')} prompts={judge_info.get('prompt_version')} cutoffs={judge_info.get('cutoffs_version')}")
    p("Episodic importance rule: " + (", ".join(f"{a} ({str(b)[:8]})" for a, b in sorted(rules, key=str)) or "n/a: no run"))
    if len(rules) > 1:
        p("WARNING: runs mix Episodic importance rules.")
    for s in na:
        p(f"{s}: n/a: no run")

    p("\n== A. COVERAGE AND VALIDITY ==")
    p(f"compared strategies: {compared}; sessions in scope: {len(sessions)}; excluded (not EVALUATED for all compared): "
      f"{len(out_of_scope)} {[f'{a}#{b}' for a, b in out_of_scope][:20]}")
    hdr = ["strategy", "sessions", "questions", "judged", "skipped(abstain)", "skipped(no_answer)", "parse_failed(answer)",
           "parse_failed(ctx)", "format_ok rate", "abstain rate"]
    tr = []
    for s in compared:
        rs = by[s]
        fo = [r["format_ok"] for r in rs if r["format_ok"] is not None]
        tr.append([s, len({r['session'] for r in rs}), len(rs), sum(r["judged"] for r in rs),
                   sum(r["skip_reason"] == "abstain" for r in rs), sum(r["skip_reason"] == "no_answer" for r in rs),
                   sum(r["parse_status"].get("answer") == "failed" for r in rs), sum(r["parse_status"].get("ctx") == "failed" for r in rs),
                   f(mean(fo)) if fo else "n/a", f(mean(r["abstained"] for r in rs))])
    out += table(hdr, tr)
    res["coverage"] = {s: len(by[s]) for s in compared}

    p("\n== B. CORRECTNESS (judge score 0-5) ==")
    clus_note = "boot = window-level cluster bootstrap (seed 1337); wilson = per-question interval (optimistic)"
    p(clus_note)
    res["correctness"] = {}
    for s in compared:
        rs = by[s]
        jd = [r for r in rs if r["answer_score"] is not None]
        ans = [r for r in jd if not r["skip_reason"]]
        sc = lambda r: r["answer_score"]
        lo, hi = st.cluster_bootstrap(clusters_of(jd, sc))
        p(f"\n[{s}] judged n={len(jd)} of {len(rs)}")
        p(f"  mean score all questions: {f(mean(map(sc, jd)))} {ci(lo, hi)} | answered only (n={len(ans)}): {f(mean(map(sc, ans)))}")
        for name, fn in SENSITIVITY:
            p(f"  {name}: " + rate_line([int(fn(r['answer_score'])) for r in jd], clusters_of(jd, lambda r, fn=fn: int(fn(r["answer_score"])))))
        p(f"  answered-precision (score>=4 among answered): {rate_line([int(r['answer_score'] >= 4) for r in ans], clusters_of(ans, lambda r: int(r['answer_score'] >= 4)))}")
        p(f"  abstain rate: {f(mean(r['abstained'] for r in rs))} (n={len(rs)})")
        p(f"  strict success {f(mean(r['strict'] for r in rs))} | lenient {f(mean(r['lenient'] for r in rs))} | "
          f"content_hit {f(mean(r['content_hit'] for r in rs))} (n={len(rs)})")
        sp = st.spearman([r["f1"] for r in jd if r["f1"] is not None], [r["answer_score"] for r in jd if r["f1"] is not None])
        p(f"  spearman(strict F1, judge score) = {f(sp, 3)} (n={len(jd)})")
        res["correctness"][s] = {"n": len(jd), "mean_all": mean(map(sc, jd)), "mean_answered": mean(map(sc, ans)),
                                 "rate_ge4": mean(int(r["answer_score"] >= 4) for r in jd), "spearman_f1": sp}
    p("\nscore distribution (counts 0..5) by strategy")
    out += table(["strategy", "n", "0", "1", "2", "3", "4", "5"],
                 [[s, len([r for r in by[s] if r["answer_score"] is not None])] +
                  [sum(r["answer_score"] == k for r in by[s]) for k in range(6)] for s in compared])
    cats = sorted({r["category"] for r in rows if r["category"]})
    p("\nby category: mean score (n) | distribution 0..5")
    for s in compared:
        for c in cats:
            rs = [r for r in by[s] if r["category"] == c and r["answer_score"] is not None]
            p(f"  {s} / {c}: {f(mean(r['answer_score'] for r in rs))} (n={len(rs)}) | " +
              " ".join(str(sum(r["answer_score"] == k for r in rs)) for k in range(6)))
    p("\ncross-table strict success vs judge score (counts 0..5)")
    for s in compared:
        for flag in (True, False):
            p(f"  {s} strict={flag}: " + " ".join(str(sum(r["strict"] == flag and r["answer_score"] == k for r in by[s])) for k in range(6)))
    p("\ndate questions")
    for s in compared:
        dq = [r for r in by[s] if r["date_gold"]]
        fr = [r["fully_resolved"] for r in dq if r["fully_resolved"] is not None]
        p(f"  {s}: n={len(dq)} fully_resolved rate {f(mean(int(x) for x in fr))} (n={len(fr)})")
        for stt in ("exact", "compatible", "incompatible", "unresolvable", "not_a_date"):
            sub = [r for r in dq if r["date_status"] == stt]
            sj = [r for r in sub if r["answer_score"] is not None]
            p(f"    date_resolved={stt}: n={len(sub)} judge score>=4 {f(mean(int(r['answer_score'] >= 4) for r in sj))} (n={len(sj)})")
    p("\nconversation-level (few conversations; treat as descriptive)")
    for s in compared:
        cv = defaultdict(list)
        for r in by[s]:
            if r["answer_score"] is not None:
                cv[r["conv_id"]].append(r["answer_score"])
        p(f"  {s}: " + "; ".join(f"{k}: {f(mean(v))} (n={len(v)})" for k, v in sorted(cv.items(), key=str)))

    p("\n== C. PAIRED COMPARISON ==")
    res["pairs"] = {}
    key = lambda r: (r["session"], r["seed"], r["turn_id"])
    for a, b in combinations(compared, 2):
        A, B = {key(r): r for r in by[a]}, {key(r): r for r in by[b]}
        common = sorted(k for k in set(A) & set(B) if A[k]["answer_score"] is not None and B[k]["answer_score"] is not None)
        diffs = [A[k]["answer_score"] - B[k]["answer_score"] for k in common]
        cl = defaultdict(list)
        for k, d in zip(common, diffs):
            cl[k[0]].append(d)
        lo, hi = st.cluster_bootstrap(cl)
        pw = st.wilcoxon_p(diffs)
        p(f"{a} vs {b}: n={len(common)} mean diff ({a}-{b}) = {f(mean(diffs), 3)} boot {ci(lo, hi, 3)} wilcoxon p={f(pw, 4)}")
        entry = {"n": len(common), "mean_diff": mean(diffs), "wilcoxon_p": pw}
        for label, fn in (("judge score>=4", lambda r: r["answer_score"] >= 4), ("strict success", lambda r: r["strict"])):
            ck = [k for k in common] if label.startswith("judge") else sorted(set(A) & set(B))
            both = sum(fn(A[k]) and fn(B[k]) for k in ck)
            oa = sum(fn(A[k]) and not fn(B[k]) for k in ck)
            ob = sum(fn(B[k]) and not fn(A[k]) for k in ck)
            pv = st.sign_test_p(oa, ob)
            p(f"  {label}: both={both} only-{a}={oa} only-{b}={ob} neither={len(ck) - both - oa - ob} (n={len(ck)}) sign-test p={pv:.4f}")
            entry[label] = {"both": both, "only_a": oa, "only_b": ob, "p": pv}
        res["pairs"][f"{a}__{b}"] = entry
    if len(compared) < 2:
        p("n/a: fewer than two strategies with runs")

    p("\n== D. RETRIEVAL AND EVIDENCE ==")
    for s in compared:
        rs = by[s]
        p(f"\n[{s}]")
        if s != "mem1":
            p(f"  id-level recall {f(mean(r['recall'] for r in rs))} precision {f(mean(r['precision'] for r in rs))} "
              f"MRR {f(mean(r['mrr'] for r in rs))} (n={len(rs)})")
            ev = [(r, evidence_levels(r)) for r in rs if r["evidence_ids"]]
            n = len(ev)
            p(f"  evidence split (n={n}): raw episode retrieved {sum(e['raw'] for _, e in ev)}, "
              f"covered only via reflection {sum(e['reflection_only'] for _, e in ev)}, none {sum(e['none'] for _, e in ev)}")
            nit = [len(r["items"]) for r in rs]
            gold = lambda r: set(r["evidence_ids"])
            distract = [sum(not (set(i.get("source_turn_ids") or []) & gold(r)) for i in r["items"]) for r in rs]
            refl_share = [mean(i.get("is_reflection") in (True, "True") for i in r["items"]) for r in rs if r["items"]]
            ctoks = [lj.approx_tokens(" ".join(i.get("content", "") for i in r["items"])) for r in rs]
            p(f"  noise: items {f(mean(nit), 1)}, distractors {f(mean(distract), 1)}, context tokens {f(mean(ctoks), 0)}, "
              f"reflection share {f(mean(refl_share))}")
            tab = Counter()
            for r, e in ev:
                if not r["items"] or r["ctx_score"] is None:
                    continue
                tab[(bool(r["ctx_supporting_ids"]), not e["none"])] += 1
            p(f"  judge-supported vs gold retrieved: both={tab[(True, True)]} judge-only={tab[(True, False)]} "
              f"gold-only={tab[(False, True)]} neither={tab[(False, False)]}")
        else:
            rec = [_token_recall(r["items"][0]["content"], r["gold"]) for r in rs if r["items"]]
            p(f"  state contains gold tokens: mean recall {f(mean(rec))}, share>=0.7 {f(mean(int(x >= 0.7) for x in rec))} (n={len(rec)})")
        jd = [r for r in rs if r["ctx_score"] is not None]
        p(f"  ctx_score mean {f(mean(r['ctx_score'] for r in jd))} (n={len(jd)}); classes: " +
          ", ".join(f"{c} {f(mean(int(r['ctx_class'] == c) for r in jd))}" for c in ("answerable", "partial", "not_answerable")))
        for c in ("answerable", "partial", "not_answerable"):
            sub = [r for r in jd if r["ctx_class"] == c and r["answer_score"] is not None]
            p(f"    ctx={c}: n={len(sub)} mean answer score {f(mean(r['answer_score'] for r in sub))} "
              f"P(score>=4) {f(mean(int(r['answer_score'] >= 4) for r in sub))}")

    p("\n== E. FAILURE TAXONOMY (share of questions; n in counts) ==")
    p("evidence present = ctx_class answerable; partial ctx counts as missing; 'of which partial' = partial answers inside *_wrong")
    res["taxonomy"] = {}
    for label, groups in (("strategy", {s: by[s] for s in compared}),
                          ("category", {f"{s}/{c}": [r for r in by[s] if r["category"] == c] for s in compared for c in cats})):
        p(f"\nby {label}")
        out += table([label, "n"] + CLASSES + ["of which partial (present wrong)", "of which partial (missing wrong)"],
                     [[k, len(v)] + [f"{sum(classify(r) == c for r in v)} ({f(mean(int(classify(r) == c) for r in v))})" for c in CLASSES] +
                      [sum(classify(r) == "evidence_present_wrong" and r["answer_class"] == "partial" for r in v),
                       sum(classify(r) == "evidence_missing_wrong" and r["answer_class"] == "partial" for r in v)]
                      for k, v in groups.items() if v])
    for s in compared:
        res["taxonomy"][s] = dict(Counter(classify(r) for r in by[s]))

    p("\n== F. EFFICIENCY ==")
    p("caveat: " + RUN_CAVEAT)
    for s in compared:
        ms = [m for m in run_meta if m["strategy"] == s]
        rs = by[s]
        ing = [x for m in ms for x in m["ingest_ms"] if x is not None]
        p(f"[{s}] ingest write ms/turn median {f(pct(ing, .5), 1)} p95 {f(pct(ing, .95), 1)} (n={len(ing)})")
        if s == "episodic":
            rf = [x for m in ms for x in m["reflection_turn_ms"] if x is not None]
            p(f"  reflection turns ms median {f(pct(rf, .5), 1)} p95 {f(pct(rf, .95), 1)} (n={len(rf)})")
        p(f"  retrieval ms median {f(pct([r['ret_ms'] for r in rs], .5), 1)} p95 {f(pct([r['ret_ms'] for r in rs], .95), 1)} | "
          f"generation ms median {f(pct([r['gen_ms'] for r in rs], .5), 1)} p95 {f(pct([r['gen_ms'] for r in rs], .95), 1)} | "
          f"total per question median {f(pct([r['total_ms'] for r in rs], .5), 1)}")
        p(f"  prompt tokens mean {f(mean(r['prompt_tokens'] for r in rs), 0)} completion tokens mean {f(mean(r['completion_tokens'] for r in rs), 1)}")
        st_tok = [x for m in ms for x in m["state_tokens"]]
        mem = f"state tokens mean {f(mean(st_tok), 0)}" if s == "mem1" else f"memories per session mean {f(mean(m['n_writes'] for m in ms), 1)}"
        p(f"  memory size: {mem}; LLM calls per session mean {f(mean(m['llm_calls'] for m in ms), 1)}")

    p("\n== G. STRATEGY-SPECIFIC ==")
    if "episodic" in compared:
        rs, ms = by["episodic"], [m for m in run_meta if m["strategy"] == "episodic"]
        p("[episodic] old-evidence coverage by evidence age (raw or reflection covers gold) | mean judge score")
        for a in ("recent", "middle", "old", "no_evidence"):
            sub = [r for r in rs if r["age"] == a]
            cov = [int(not evidence_levels(r)["none"]) for r in sub if r["evidence_ids"]]
            p(f"  {a}: coverage {f(mean(cov))} (n={len(cov)}) | judge {f(mean(r['answer_score'] for r in sub))} (n={len(sub)})")
        imp = [x for m in ms for x in m["importance"]]
        p(f"  importance mean {f(mean(imp))} sd {f(statistics.pstdev(imp) if imp else None)} (n={len(imp)})")
        pos, neg = [], []
        for m in ms:
            for t, v in m["importance_by_turn"].items():
                (pos if t in set(m["gold_union"]) else neg).append(v)
        p(f"  importance AUC for gold-evidence turns: {f(st.auc(pos, neg), 3)} (pos={len(pos)}, neg={len(neg)})")
        nw = sum(m["n_writes"] for m in ms)
        p(f"  reflection share of memories: {f(sum(m['n_reflections'] for m in ms) / nw if nw else None)}")
    else:
        p("[episodic] n/a: no run")
    if "rag" in compared:
        rs = by["rag"]
        found = []
        for r in rs:
            g = set(r["evidence_ids"])
            hit = [i for i in r["items"] if set(i.get("source_turn_ids") or []) & g]
            if g:
                found.append(min(hit, key=lambda i: int(i["rank"])) if hit else None)
        hits = [x for x in found if x]
        p(f"[rag] gold evidence retrieved {len(hits)}/{len(found)}; mean rank when found {f(mean(int(x['rank']) for x in hits))} "
          f"mean score {f(mean(float(x['score']) for x in hits), 3)}")
    else:
        p("[rag] n/a: no run")
    if "mem1" in compared:
        ms = [m for m in run_meta if m["strategy"] == "mem1"]
        fq = [r["format_ok"] for r in by["mem1"] if r["format_ok"] is not None]
        fw = [x for m in ms for x in m["format_ok_writes"]]
        p(f"[mem1] format_ok queries {f(mean(int(x) for x in fq))} (n={len(fq)}) ingest {f(mean(int(bool(x)) for x in fw))} (n={len(fw)}); "
          f"state tokens mean {f(mean(x for m in ms for x in m['state_tokens']), 0)}; stray tool calls ingest "
          f"{sum(m['stray_ingest_tool'] for m in ms)} query {sum(bool(r['stray_query_tool']) for r in by['mem1'])}")
        p("  gold-fact retention in the state at query time: see section D (token recall)")
    else:
        p("[mem1] n/a: no run")

    p(f"\n== H. DISAGREEMENT REVIEW (top {topn}) ==")
    dis = [r for r in rows if r["answer_score"] is not None and
           ((r["answer_score"] >= 4 and not r["strict"]) or (r["answer_score"] <= 1 and r["strict"]))]
    dis.sort(key=lambda r: -abs(r["answer_score"] - 5 * r["strict"]))
    for r in dis[:topn]:
        p(f"- {r['strategy']} {r['session']} {r['turn_id']} judge={r['answer_score']} strict={r['strict']} f1={f(r['f1'])} | "
          f"Q: {r['question']} | gold: {r['gold']} | answer: {r['answer']} | reason: {r['answer_reason']}")
    p("-- date_resolved vs judge --")
    dd = [r for r in rows if r["answer_score"] is not None and r["date_status"] and
          ((r["date_status"] in ("exact", "compatible") and r["answer_score"] <= 1) or
           (r["date_status"] == "incompatible" and r["answer_score"] >= 4))]
    for r in dd[:topn]:
        p(f"- {r['strategy']} {r['session']} {r['turn_id']} date={r['date_status']} judge={r['answer_score']} | "
          f"Q: {r['question']} | gold: {r['gold']} | answer: {r['answer']} | reason: {r['answer_reason']}")
    res["disagreements"] = {"judge_vs_strict": len(dis), "date_vs_judge": len(dd)}
    return out, res


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", action="append", required=True, type=Path)
    ap.add_argument("--judge-dir", required=True, type=Path)
    ap.add_argument("--strategies", nargs="+", default=["rag", "episodic", "mem1"])
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--top", type=int, default=15)
    args = ap.parse_args(argv)
    out_dir = args.out or args.judge_dir / "analysis"
    lj.assert_outside(out_dir, args.root)
    info_path = args.judge_dir / "run_info.json"
    info = jload(info_path) or jload(next(iter(sorted(args.judge_dir.glob("run_info.shard*.json"))), info_path), {})
    rows, run_meta, compared, excluded, oos, _ = build(args.root, args.judge_dir, args.strategies)
    if not rows:
        raise SystemExit("no evaluated LoCoMo runs in scope")
    lines, res = analyze(rows, run_meta, compared, excluded, oos, info or {}, args.strategies, args.top)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "analysis_locomo_judged.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (out_dir / "analysis_locomo_judged.json").write_text(json.dumps(res, indent=2, default=str), encoding="utf-8")
    cols = ["strategy", "session", "conv_id", "seed", "turn_id", "category", "question", "gold", "answer", "answer_score",
            "answer_class", "fully_resolved", "skip_reason", "ctx_score", "ctx_class", "strict", "lenient", "content_hit",
            "f1", "abstained", "format_ok", "date_status", "age", "recall", "mrr"]
    with (out_dir / "questions_merged.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())
