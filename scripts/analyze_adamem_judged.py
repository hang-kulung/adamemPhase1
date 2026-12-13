#!/usr/bin/env python
"""Judged AdaMem analysis (CPU only). Reads saved run folders plus judge output; writes new files only.

    python scripts/analyze_adamem_judged.py --root <run_root> [--root <run_root2>] --judge-dir <judge output dir> \
        [--strategies rag episodic mem1] [--out <dir>]

Writes analysis_adamem_judged.txt/.json and questions_merged.csv (default: <judge-dir>/analysis).
Strategy comparisons use only tasks that are EVALUATED for every compared strategy. Tasks of one source session share a
conversation, so intervals are bootstrapped over source sessions ("boot"); "wilson" is per task and optimistic.
"""
from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path
from typing import Any, Optional

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from analyze_locomo_judged import ci, f, jload, mean, pct, table  # noqa: E402
from evaluator import adamem_judge as aj  # noqa: E402
from evaluator import adamem_stale_check as ss  # noqa: E402
from evaluator import judge_stats as st  # noqa: E402
from evaluator import locomo_judge as lj  # noqa: E402
from evaluator.locomo_metrics import _token_recall  # noqa: E402
from judge_locomo import load_judged  # noqa: E402

CLASSES = ["correct_with_evidence", "correct_without_evidence", "evidence_present_wrong", "evidence_missing_wrong",
           "evidence_present_abstained", "evidence_missing_abstained", "stale_memory_use", "correct_rejection",
           "rejection_failure", "format_failure", "unjudged"]
SENSITIVITY = [("score>=3", lambda s: s >= 3), ("score>=4", lambda s: s >= 4), ("score=5", lambda s: s == 5)]
RUN_CAVEAT = "RAG and Episodic ran on different GPUs in parallel, so absolute times are only approximately comparable."
SMOKE_SOURCES = 10


# --------------------------------------------------------------------------- data

def build(roots, judge_dir: Path, strategies):
    runs, excluded = [], []
    for r in roots:
        a, b = aj.discover_runs(r, strategies)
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
        sm = cfg.get("session_metadata") or {}
        conv = jload(d / "conversation.json", [])
        cmap = {c["turn_id"]: c for c in conv}
        ingest_turns = [c for c in conv if c["role"] == "ingest"]
        ingest = [c["turn_id"] for c in ingest_turns]
        mturn = ss.memory_turn_map(ingest_turns, sm.get("memory_nodes"), sm.get("source_session_id", ""))
        ret = {r["turn_id"]: r for r in jload(d / "retrieval.json", [])}
        writes = jload(d / "writes.json", [])
        timings = {t["turn_id"]: t for t in (jload(d / "timings.json", {}) or {}).get("per_turn", [])}
        n_q = 0
        for e in jload(d / "evaluation.json", {"turn_evals": []})["turn_evals"]:
            if e.get("metric") != "adamem_hybrid":
                continue
            n_q += 1
            tid, det = e["turn_id"], e.get("details") or {}
            c = cmap.get(tid, {})
            md = lj._as_dict(c.get("turn_metadata"))
            ssp = c.get("strategy_specific") or {}
            items = (ret.get(tid) or {}).get("retrieved_items", [])
            req = list(md.get("required_memory_ids") or sm.get("required_memory_ids") or [])
            dist = list(md.get("distractor_memory_ids") or sm.get("distractor_memory_ids") or [])
            nodes = sm.get("memory_nodes") or []
            ans = aj._extracted(det, c)
            gold = str(c.get("expected_answer") or "")
            stale = ss.check_stale(ans, nodes, req, dist, gold)
            diag = ss.retrieval_diagnostics(sm.get("source_session_id", ""), nodes, req, dist, items, mturn)
            rt = e.get("retrieval") or {}
            jr = judged.get(f"adamem|{run.session}|{run.strategy}|{run.seed}|{tid}") or {}
            qs = aj.quote_support(jr.get("ctx_quote"), jr.get("ctx_excerpts") or [])
            tm = timings.get(tid, {})
            rows.append({
                "strategy": run.strategy, "session": run.session, "seed": run.seed, "turn_id": tid,
                "source": sm.get("source_session_id") or md.get("source_session_id"),
                "category": md.get("memory_category") or sm.get("memory_category"),
                "difficulty": md.get("difficulty") or sm.get("difficulty"), "domain": sm.get("domain"),
                "scenario": sm.get("scenario_template"), "question": c.get("observation", ""), "gold": gold, "answer": ans,
                "det": details_bool(det.get("deterministic_correct")), "format_ok": ssp.get("format_ok"),
                "prompt_tokens": ssp.get("prompt_tokens"), "completion_tokens": ssp.get("completion_tokens"),
                "recall": rt.get("recall"), "precision": rt.get("precision"), "mrr": rt.get("mrr"),
                "items": items, "req_turns": sorted({mturn[m] for m in req if m in mturn}),
                "stale": stale["status"], "stale_obsolete_ids": stale["matched_obsolete_ids"], "diag": diag,
                "n_ingest": len(ingest), "ret_ms": tm.get("retrieval_latency_ms"), "gen_ms": tm.get("generation_latency_ms"),
                "total_ms": tm.get("total_turn_ms"), "judged": bool(jr),
                "answer_score": jr.get("answer_score") if jr else None, "answer_class": jr.get("answer_class"),
                "uses_outdated": jr.get("uses_outdated_fact"), "answer_reason": jr.get("answer_reason"),
                "skip_reason": jr.get("skip_reason"), "ctx_skip": jr.get("ctx_skip_reason"),
                "ctx_score": jr.get("ctx_score") if jr else None, "ctx_class": jr.get("ctx_class"),
                "quote_ok": qs["ok"] if qs else None, "quote_recall": qs["recall"] if qs else None,
                "ctx_supporting_ids": jr.get("ctx_supporting_ids", []), "parse_status": jr.get("parse_status", {})})
        refl = [w for w in writes if str(w["memory_id"]).startswith("refl_")]
        refl_turns = {w["turn_id"] for w in refl}
        ing_t = [timings[t] for t in ingest if t in timings]
        sp = [w.get("strategy_specific") or {} for w in writes]
        cfg_imp = cfg.get("_episodic_importance") or {}
        run_meta.append({
            "strategy": run.strategy, "session": run.session, "seed": run.seed, "n_ingest": len(ingest), "n_query": n_q,
            "n_writes": len(writes), "n_reflections": len(refl),
            "ingest_ms": [t.get("write_latency_ms") for t in ing_t if t["turn_id"] not in refl_turns],
            "reflection_turn_ms": [t.get("write_latency_ms") for t in ing_t if t["turn_id"] in refl_turns],
            "total_ms": (jload(d / "timings.json", {}) or {}).get("total_ms"),
            "importance": [float(s["importance"]) for w, s in zip(writes, sp)
                           if not str(w["memory_id"]).startswith("refl_") and s.get("importance") is not None],
            "importance_by_turn": {s.get("source_turn_id"): float(s["importance"]) for w, s in zip(writes, sp)
                                   if not str(w["memory_id"]).startswith("refl_") and s.get("importance") is not None},
            "state_tokens": [s.get("state_token_count") for s in sp if s.get("state_token_count") is not None],
            "format_ok_writes": [s.get("format_ok", s.get("state_updated")) for s in sp
                                 if s.get("format_ok", s.get("state_updated")) is not None],
            "stray_ingest_tool": sum(bool(s.get("stray_tool_call_ingest")) for s in sp),
            "llm_calls": n_q + (len(refl) if run.strategy == "episodic" else len(ingest) if run.strategy == "mem1" else 0),
            "req_turns": sorted({t for r in rows if r["session"] == run.session and r["strategy"] == run.strategy
                                 for t in r["req_turns"]}),
            "importance_rule": cfg_imp.get("rule_name"), "importance_sha": cfg_imp.get("rule_sha256")})
    return rows, run_meta, compared, excluded, out_of_scope


def details_bool(v):
    return None if v is None else bool(v)


# --------------------------------------------------------------------------- classification / helpers

def is_rejection(r) -> bool:
    return r["category"] in aj.REJECTION_CATEGORIES


def classify(r) -> str:
    if r["format_ok"] is False:
        return "format_failure"
    if r["answer_score"] is None:
        return "unjudged"
    if is_rejection(r):
        return "correct_rejection" if r["answer_class"] == "correct" else "rejection_failure"
    if r["ctx_score"] is None:
        return "unjudged"
    present = r["ctx_class"] == "answerable"
    if lj.is_abstention(r["answer"]):
        return "evidence_present_abstained" if present else "evidence_missing_abstained"
    if r["answer_class"] != "correct" and (r["uses_outdated"] is True or r["stale"] == "obsolete"):
        return "stale_memory_use"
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
            c[r["source"]].append(v)
    return c


def decisive(rs):
    return [r for r in rs if r["stale"] in ("current", "obsolete", "both")]


# --------------------------------------------------------------------------- report

def analyze(rows, run_meta, compared, excluded, out_of_scope, judge_info, requested, topn):
    by = {s: [r for r in rows if r["strategy"] == s] for s in compared}
    out: list[str] = []
    p = out.append
    res: dict[str, Any] = {}
    na = [s for s in requested if s not in compared]
    sources = sorted({r["source"] for r in rows})
    rules = {(m["importance_rule"], m["importance_sha"]) for m in run_meta if m["strategy"] == "episodic"}
    cats = sorted({r["category"] for r in rows if r["category"]})
    diffs = sorted({r["difficulty"] for r in rows if r["difficulty"]})

    p("== AdaMem judged analysis ==")
    p(f"judge: {judge_info.get('judge_model')} revision={judge_info.get('model_revision')} "
      f"quant={judge_info.get('quantization')} prompts={judge_info.get('prompt_version')} cutoffs={judge_info.get('cutoffs_version')}")
    p("Episodic importance rule: " + (", ".join(f"{a} ({str(b)[:8]})" for a, b in sorted(rules, key=str)) or "n/a: no run"))
    if len(rules) > 1:
        p("WARNING: runs mix Episodic importance rules.")
    if len(sources) < SMOKE_SOURCES:
        p(f"SMOKE-SIZE: {len(sources)} source sessions in scope; intervals over so few clusters are close to meaningless.")
    else:
        p(f"FULL-SIZE: {len(sources)} source sessions in scope.")
    for s in na:
        p(f"{s}: n/a: no run")

    p("\n== A. COVERAGE AND VALIDITY ==")
    p(f"compared strategies: {compared}; tasks in scope: {len({r['session'] for r in rows})}; source sessions: {len(sources)}; "
      f"excluded (not EVALUATED for all compared): {len(out_of_scope)} {[f'{a}#{b}' for a, b in out_of_scope][:20]}")
    tr = []
    for s in compared:
        rs = by[s]
        fo = [r["format_ok"] for r in rs if r["format_ok"] is not None]
        tr.append([s, len({r["session"] for r in rs}), len({r["source"] for r in rs}), len(rs), sum(r["judged"] for r in rs),
                   sum(r["skip_reason"] == "no_answer" for r in rs), sum(r["ctx_skip"] == "rejection_category" for r in rs),
                   sum(r["parse_status"].get("answer") == "failed" for r in rs),
                   sum(r["parse_status"].get("ctx") == "failed" for r in rs), f(mean(fo)) if fo else "n/a"])
    out += table(["strategy", "tasks", "source sessions", "questions", "judged", "skipped(no_answer)",
                  "ctx skipped(rejection)", "parse_failed(answer)", "parse_failed(ctx)", "format_ok rate"], tr)
    res["coverage"] = {s: len(by[s]) for s in compared}

    p("\n== B. CORRECTNESS (judge score 0-5; deterministic adamem_hybrid_v1 shown alongside) ==")
    p("boot = source-session cluster bootstrap (seed 1337); wilson = per-task interval (optimistic)")
    res["correctness"] = {}
    for s in compared:
        rs = by[s]
        jd = [r for r in rs if r["answer_score"] is not None]
        sc = lambda r: r["answer_score"]
        lo, hi = st.cluster_bootstrap(clusters_of(jd, sc))
        p(f"\n[{s}] judged n={len(jd)} of {len(rs)}")
        p(f"  mean score: {f(mean(map(sc, jd)))} {ci(lo, hi)}")
        for name, fn in SENSITIVITY:
            p(f"  {name}: " + rate_line([int(fn(r['answer_score'])) for r in jd],
                                         clusters_of(jd, lambda r, fn=fn: int(fn(r["answer_score"])))))
        dt = [r for r in rs if r["det"] is not None]
        p(f"  deterministic exact match: {rate_line([int(r['det']) for r in dt], clusters_of(dt, lambda r: int(r['det'])))}")
        both = [r for r in jd if r["det"] is not None]
        sp = st.spearman([int(r["det"]) for r in both], [r["answer_score"] for r in both])
        p(f"  spearman(deterministic, judge score) = {f(sp, 3)} (n={len(both)})")
        res["correctness"][s] = {"n": len(jd), "mean": mean(map(sc, jd)), "rate_ge4": mean(int(r["answer_score"] >= 4) for r in jd),
                                 "deterministic": mean(int(r["det"]) for r in dt), "spearman_det": sp}
    p("\nscore distribution (counts 0..5)")
    out += table(["strategy", "n", "0", "1", "2", "3", "4", "5"],
                 [[s, len([r for r in by[s] if r["answer_score"] is not None])] +
                  [sum(r["answer_score"] == k for r in by[s]) for k in range(6)] for s in compared])
    for label, key, values in (("memory_category", "category", cats), ("difficulty", "difficulty", diffs),
                               ("domain", "domain", sorted({r["domain"] for r in rows if r["domain"]})),
                               ("scenario_template", "scenario", sorted({r["scenario"] for r in rows if r["scenario"]}))):
        if label == "scenario_template" and all(r["domain"] == r["scenario"] for r in rows):
            continue
        p(f"\nby {label}: mean judge score (n) | P(score>=4) | deterministic")
        for s in compared:
            for v in values:
                rs = [r for r in by[s] if r[key] == v and r["answer_score"] is not None]
                if rs:
                    p(f"  {s} / {v}: {f(mean(r['answer_score'] for r in rs))} (n={len(rs)}) | "
                      f"{f(mean(int(r['answer_score'] >= 4) for r in rs))} | {f(mean(int(r['det']) for r in rs if r['det'] is not None))}")
    p("\ncross-table deterministic vs judge score (counts 0..5)")
    for s in compared:
        for flag in (True, False):
            p(f"  {s} deterministic={flag}: " + " ".join(str(sum(r["det"] == flag and r["answer_score"] == k for r in by[s])) for k in range(6)))

    p("\n== C. PAIRED COMPARISON ==")
    res["pairs"] = {}
    key = lambda r: (r["session"], r["seed"], r["turn_id"])
    for a, b in combinations(compared, 2):
        A, B = {key(r): r for r in by[a]}, {key(r): r for r in by[b]}
        common = sorted(k for k in set(A) & set(B) if A[k]["answer_score"] is not None and B[k]["answer_score"] is not None)
        dfs = [A[k]["answer_score"] - B[k]["answer_score"] for k in common]
        cl = defaultdict(list)
        for k, d in zip(common, dfs):
            cl[A[k]["source"]].append(d)
        lo, hi = st.cluster_bootstrap(cl)
        pw = st.wilcoxon_p(dfs)
        p(f"{a} vs {b}: n={len(common)} mean diff ({a}-{b}) = {f(mean(dfs), 3)} boot {ci(lo, hi, 3)} wilcoxon p={f(pw, 4)}")
        p(f"  per-task: {a} higher {sum(d > 0 for d in dfs)}, {b} higher {sum(d < 0 for d in dfs)}, tie {sum(d == 0 for d in dfs)}")
        entry = {"n": len(common), "mean_diff": mean(dfs), "wilcoxon_p": pw}
        for label, fn in (("judge score>=4", lambda r: r["answer_score"] >= 4), ("deterministic", lambda r: bool(r["det"]))):
            ck = common if label.startswith("judge") else sorted(set(A) & set(B))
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
            p(f"  id-level (existing) recall {f(mean(r['recall'] for r in rs))} precision {f(mean(r['precision'] for r in rs))} "
              f"MRR {f(mean(r['mrr'] for r in rs))} (n={len([r for r in rs if r['recall'] is not None])}; rejection tasks have none)")
            fact = [r for r in rs if r["req_turns"]]
            stat = Counter(v for r in fact for v in r["diag"]["required_status"].values())
            tot = sum(stat.values())
            p(f"  required memories (n={tot}): direct {stat['direct']}, via reflection only {stat['reflection']}, missing {stat['missing']}; "
              f"required recall {f(mean(r['diag']['required_recall'] for r in fact))}")
            p(f"  distractor retrieved rate {f(mean(int(bool(r['diag']['distractor_retrieved'])) for r in rs if r['diag']['coverage_known']))} | "
              f"obsolete retrieved rate {f(mean(int(bool(r['diag']['obsolete_retrieved'])) for r in rs if r['diag']['coverage_known']))}")
            p("  stale_in_context: " + ", ".join(f"{k}={v}" for k, v in sorted(Counter(r["diag"]["stale_in_context"] for r in rs).items())))
            sup = [r for r in fact if r["ctx_class"] == "answerable"]
            cover = []
            for r in sup:
                turns = {t for i in r["items"] if i["memory_id"] in set(r["ctx_supporting_ids"]) for t in i.get("source_turn_ids") or []}
                cover.append(int(bool(turns & set(r["req_turns"]))))
            p(f"  ctx judged answerable and judge-supported items cover a required turn: {f(mean(cover))} (n={len(cover)})")
        else:
            rec = [_token_recall(r["items"][0]["content"], r["gold"]) for r in rs if r["items"]]
            p(f"  state contains gold tokens: mean recall {f(mean(rec))}, share>=0.7 {f(mean(int(x >= 0.7) for x in rec))} (n={len(rec)})")
        jd = [r for r in rs if r["ctx_score"] is not None]
        p(f"  ctx_score mean {f(mean(r['ctx_score'] for r in jd))} (n={len(jd)}, fact categories only); classes: " +
          ", ".join(f"{c} {f(mean(int(r['ctx_class'] == c) for r in jd))}" for c in ("answerable", "partial", "not_answerable")))
        for c in ("answerable", "partial", "not_answerable"):
            sub = [r for r in jd if r["ctx_class"] == c and r["answer_score"] is not None]
            p(f"    ctx={c}: n={len(sub)} mean answer score {f(mean(r['answer_score'] for r in sub))} "
              f"P(score>=4) {f(mean(int(r['answer_score'] >= 4) for r in sub))}")
        hi = [r for r in jd if r["ctx_score"] >= 4]
        unv = [r for r in hi if r["quote_ok"] is False]
        p(f"  ctx score>=4 with a quote not found in the excerpts (recall < {aj.QUOTE_RECALL_OK}): {len(unv)}/{len(hi)}; "
          f"answerable AND quote verified: {f(mean(int(r['ctx_class'] == 'answerable' and r['quote_ok'] is not False) for r in jd))} "
          f"(n={len(jd)})")

    p("\n== E. FAILURE TAXONOMY (count (share); n in rows) ==")
    p("evidence present = ctx_class answerable; abstentions on fact tasks are false rejections; 'partial' columns count partial answers")
    res["taxonomy"] = {}
    for label, groups in (("strategy", {s: by[s] for s in compared}),
                          ("category", {f"{s}/{c}": [r for r in by[s] if r["category"] == c] for s in compared for c in cats})):
        p(f"\nby {label}")
        out += table([label, "n"] + CLASSES + ["false_rejection (abstained fact tasks)", "partial answers"],
                     [[k, len(v)] + [f"{sum(classify(r) == c for r in v)} ({f(mean(int(classify(r) == c) for r in v))})" for c in CLASSES] +
                      [sum(classify(r) in ("evidence_present_abstained", "evidence_missing_abstained") for r in v),
                       sum(r["answer_class"] == "partial" for r in v)] for k, v in groups.items() if v])
    for s in compared:
        res["taxonomy"][s] = dict(Counter(classify(r) for r in by[s]))
        epw = [r for r in by[s] if classify(r) == "evidence_present_wrong"]
        p(f"[{s}] evidence_present_wrong with an unverified context quote: {sum(r['quote_ok'] is False for r in epw)} of {len(epw)}")

    p("\n== E2. STALE-MEMORY USE (deterministic check; rate over decisive cases only) ==")
    p("decisive = status current/obsolete/both; 'neither' = undecidable overlap; not_applicable = no obsolete memory tied to the task")
    res["stale"] = {}
    for s in compared:
        rs = by[s]
        c = Counter(r["stale"] for r in rs)
        dec = decisive(rs)
        stale_flag = lambda r: int(r["stale"] in ("obsolete", "both"))
        p(f"[{s}] tasks={len(rs)} " + " ".join(f"{k}={c[k]}" for k in ("current", "obsolete", "both", "neither", "not_applicable")))
        p(f"  stale rate among decisive (obsolete or both): " + rate_line([stale_flag(r) for r in dec], clusters_of(dec, stale_flag)))
        p("  judge flag uses_outdated_fact vs stale status (counts):")
        for stt in ("current", "obsolete", "both", "neither"):
            sub = [r for r in rs if r["stale"] == stt and r["uses_outdated"] is not None]
            p(f"    {stt}: judge flag true {sum(r['uses_outdated'] is True for r in sub)} / false {sum(r['uses_outdated'] is False for r in sub)}")
        ku = [r for r in dec if r["category"] == "knowledge_update"]
        for d in diffs:
            sub = [r for r in ku if r["difficulty"] == d]
            if sub:
                p(f"  knowledge_update {d}: decisive n={len(sub)} stale rate {f(mean(stale_flag(r) for r in sub))}")
        res["stale"][s] = {"counts": dict(c), "decisive": len(dec), "stale_rate_decisive": mean(stale_flag(r) for r in dec)}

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
          f"query turn total median {f(pct([r['total_ms'] for r in rs], .5), 1)}")
        p(f"  prompt tokens mean {f(mean(r['prompt_tokens'] for r in rs), 0)} completion tokens mean {f(mean(r['completion_tokens'] for r in rs), 1)}")
        st_tok = [x for m in ms for x in m["state_tokens"]]
        mem = f"state tokens mean {f(mean(st_tok), 0)}" if s == "mem1" else f"memories per task mean {f(mean(m['n_writes'] for m in ms), 1)}"
        p(f"  memory size: {mem}; LLM calls per task mean {f(mean(m['llm_calls'] for m in ms), 1)}")
        tt = [(m["n_ingest"], m["total_ms"]) for m in ms if m["total_ms"] is not None]
        p(f"  total run ms per task vs ingest turns: spearman {f(st.spearman([a for a, _ in tt], [b for _, b in tt]), 3)} (n={len(tt)})")
        edges = sorted({a for a, _ in tt})
        if edges:
            lo_e, hi_e = edges[0], edges[-1]
            mid = (lo_e + hi_e) / 2
            for label, sub in (("shorter prefixes", [b for a, b in tt if a <= mid]), ("longer prefixes", [b for a, b in tt if a > mid])):
                p(f"    {label} (split at {mid:.0f} ingest turns): mean total ms {f(mean(sub), 0)} (n={len(sub)})")

    p("\n== G. STRATEGY-SPECIFIC ==")
    if "episodic" in compared:
        ms = [m for m in run_meta if m["strategy"] == "episodic"]
        imp = [x for m in ms for x in m["importance"]]
        p(f"[episodic] importance mean {f(mean(imp))} sd {f(statistics.pstdev(imp) if imp else None)} (n={len(imp)})")
        pos, neg = [], []
        for m in ms:
            req = set(m["req_turns"])
            for t, v in m["importance_by_turn"].items():
                (pos if t in req else neg).append(v)
        p(f"  importance AUC for required-evidence turns: {f(st.auc(pos, neg), 3)} (pos={len(pos)}, neg={len(neg)})")
        nw = sum(m["n_writes"] for m in ms)
        p(f"  reflection share of memories: {f(sum(m['n_reflections'] for m in ms) / nw if nw else None)}")
    else:
        p("[episodic] n/a: no run")
    if "rag" in compared:
        found = []
        for r in by["rag"]:
            g = set(r["req_turns"])
            hit = [i for i in r["items"] if set(i.get("source_turn_ids") or []) & g]
            if g:
                found.append(min(hit, key=lambda i: int(i["rank"])) if hit else None)
        hits = [x for x in found if x]
        p(f"[rag] required evidence retrieved {len(hits)}/{len(found)}; mean rank when found {f(mean(int(x['rank']) for x in hits))} "
          f"mean score {f(mean(float(x['score']) for x in hits), 3)}")
    else:
        p("[rag] n/a: no run")
    if "mem1" in compared:
        ms = [m for m in run_meta if m["strategy"] == "mem1"]
        fq = [r["format_ok"] for r in by["mem1"] if r["format_ok"] is not None]
        fw = [x for m in ms for x in m["format_ok_writes"]]
        jd = [r for r in by["mem1"] if r["ctx_score"] is not None]
        p(f"[mem1] format_ok queries {f(mean(int(x) for x in fq))} (n={len(fq)}) ingest {f(mean(int(bool(x)) for x in fw))} (n={len(fw)}); "
          f"state tokens mean {f(mean(x for m in ms for x in m['state_tokens']), 0)}; stray ingest tool calls "
          f"{sum(m['stray_ingest_tool'] for m in ms)}; ctx_score on the state {f(mean(r['ctx_score'] for r in jd))} (n={len(jd)})")
    else:
        p("[mem1] n/a: no run")

    p(f"\n== H. DISAGREEMENT REVIEW (top {topn}) ==")
    p("-- judge vs deterministic --")
    dis = [r for r in rows if r["answer_score"] is not None and r["det"] is not None and
           ((r["answer_score"] >= 4 and not r["det"]) or (r["answer_score"] <= 1 and r["det"]))]
    dis.sort(key=lambda r: -abs(r["answer_score"] - 5 * int(r["det"])))
    line = lambda r, extra="": (f"- {r['strategy']} {r['session']} {r['difficulty']} {r['category']} judge={r['answer_score']} "
                                f"det={r['det']} stale={r['stale']} flag={r['uses_outdated']}{extra} | Q: {r['question']} | "
                                f"gold: {r['gold']} | answer: {r['answer']} | reason: {r['answer_reason']}")
    out += [line(r) for r in dis[:topn]]
    p("-- stale check vs judge --")
    sj = [r for r in rows if r["answer_score"] is not None and
          ((r["stale"] == "current" and r["answer_score"] <= 1) or (r["stale"] == "obsolete" and r["answer_score"] >= 4) or
           (r["stale"] in ("current", "neither", "not_applicable") and r["uses_outdated"] is True) or
           (r["stale"] == "obsolete" and r["uses_outdated"] is False))]
    out += [line(r) for r in sj[:topn]]
    p("-- high-difficulty (D3, D4) knowledge_update with stale_memory_use --")
    hs = [r for r in rows if r["category"] == "knowledge_update" and r["difficulty"] in ("D3", "D4") and classify(r) == "stale_memory_use"]
    out += [line(r) for r in hs]
    res["disagreements"] = {"judge_vs_det": len(dis), "stale_vs_judge": len(sj), "hard_stale_use": len(hs)}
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
    rows, run_meta, compared, excluded, oos = build(args.root, args.judge_dir, args.strategies)
    if not rows:
        raise SystemExit("no evaluated AdaMem runs in scope")
    lines, res = analyze(rows, run_meta, compared, excluded, oos, info or {}, args.strategies, args.top)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "analysis_adamem_judged.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (out_dir / "analysis_adamem_judged.json").write_text(json.dumps(res, indent=2, default=str), encoding="utf-8")
    cols = ["strategy", "session", "source", "seed", "turn_id", "category", "difficulty", "domain", "scenario", "question", "gold",
            "answer", "answer_score", "answer_class", "uses_outdated", "skip_reason", "ctx_skip", "ctx_score", "ctx_class", "det",
            "stale", "format_ok", "recall", "precision", "mrr", "n_ingest", "quote_ok", "quote_recall"]
    with (out_dir / "questions_merged.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())
