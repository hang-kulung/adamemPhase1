#!/usr/bin/env python
"""Strength / weakness analysis of the memory strategies on LoCoMo runs (RAG, Episodic, MEM1).

    python scripts/analyze_locomo.py outputs/<run>
    python scripts/analyze_locomo.py outputs/<run> --focus rag episodic

Run scripts/rescore_locomo.py first on runs made with the old scorer. Reads only saved artifacts (no model).
Writes <root>/analysis_locomo.txt, analysis_locomo.json and analysis_questions.csv.

Every metric is defined for all strategies. "Evidence available" means:
    rag / episodic : at least one gold evidence turn was among the retrieved items
    mem1           : the gold answer text is present in the <IS> state used to answer (MEM1 has no
                     per-turn retrieval, so evidence ids cannot be matched)
Success = coverage x reader skill:  P(correct) = P(evidence available) * P(correct | evidence available).
"""
from __future__ import annotations

import argparse
import ast
import csv
import json
import math
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from evaluator.locomo_metrics import date_match, is_abstention, _token_recall  # noqa: E402

TAXONOMY = {
    "CORRECT": "strictly correct",
    "FORMAT_ONLY": "right content, strict fail (verbose / wrong date qualifier)",
    "ABSTAIN_EVIDENCE_PRESENT": "said 'no information' although evidence was available (reader)",
    "ABSTAIN_EVIDENCE_MISSING": "said 'no information', evidence missing (memory)",
    "WRONG_EVIDENCE_PRESENT": "wrong answer although evidence was available (reader)",
    "WRONG_EVIDENCE_MISSING": "wrong answer, evidence missing (memory)",
}


def load(p: Path, default=None):
    return json.load(open(p)) if p.exists() else default


def as_list(x):
    if isinstance(x, str):
        try:
            return list(ast.literal_eval(x))
        except (ValueError, SyntaxError):
            return []
    return list(x or [])


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def sign_test_p(b: int, c: int) -> float:
    """Two-sided exact binomial test on the discordant pairs (b = only A right, c = only B right)."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def fmt(x, d=2):
    return "-" if x is None else f"{x:.{d}f}"


def age_bucket(frac):
    return "no_evidence" if frac is None else "recent" if frac < 1 / 3 else "middle" if frac < 2 / 3 else "old"


def collect(root: Path) -> list[dict]:
    rows = []
    for cfg in sorted((root / "raw").rglob("config.json")):
        d = cfg.parent
        if (load(d / "status.json", {}) or {}).get("status") != "EVALUATED":
            continue
        strategy, session, seed = d.parent.name, d.parent.parent.name, d.name
        conv = load(d / "conversation.json", [])
        ingest_ids = [c["turn_id"] for c in conv if c["role"] == "ingest"]
        pos = {t: i for i, t in enumerate(ingest_ids)}
        cmap = {c["turn_id"]: c for c in conv}
        ret = {r["turn_id"]: r for r in load(d / "retrieval.json", [])}
        run_ms = (load(d / "metrics.json", {}) or {}).get("total_ms")
        for e in (load(d / "evaluation.json", {"turn_evals": []}))["turn_evals"]:
            det = e.get("details") or {}
            if e.get("metric") != "locomo_f1":
                continue
            c, items = cmap[e["turn_id"]], (ret.get(e["turn_id"]) or {}).get("retrieved_items", [])
            gold_ids = as_list(c.get("evidence_turn_ids"))
            ctx = "\n".join(i["content"] for i in items)
            gold, answer = det.get("gold_used", ""), det.get("extracted_answer", "")
            if det.get("date_gold"):
                ctx_gold = date_match(gold, ctx)[1]
            else:
                ctx_gold = _token_recall(ctx, gold) >= 0.7
            if strategy == "mem1":
                evidence = ctx_gold
                recall = mrr = prec = first_rank = None
            else:
                rt = e.get("retrieval") or {}
                recall, mrr, prec = rt.get("recall"), rt.get("mrr"), rt.get("precision")
                hit_ranks = [i["rank"] for i in items if set(i.get("source_turn_ids", [])) & set(gold_ids)]
                first_rank = min(hit_ranks) if hit_ranks else None
                evidence = bool(recall and recall > 0)
            ev_pos = [pos[g] for g in gold_ids if g in pos]
            frac = (len(ingest_ids) - 1 - max(ev_pos)) / len(ingest_ids) if ev_pos else None
            success, content = bool(det.get("success")), bool(det.get("content_hit"))
            abstained = bool(det.get("abstained", is_abstention(answer)))
            tax = ("CORRECT" if success else "FORMAT_ONLY" if content else
                   ("ABSTAIN_" if abstained else "WRONG_") + ("EVIDENCE_PRESENT" if evidence else "EVIDENCE_MISSING"))
            rows.append({
                "strategy": strategy, "session": session, "seed": seed, "qid": e["turn_id"],
                "category": e.get("category"), "gold": gold, "answer": answer, "success": success,
                "success_lenient": bool(det.get("success_lenient", success)), "f1": float(det.get("f1", e["answer_accuracy"])),
                "f1_raw": float(det.get("f1_raw", e["answer_accuracy"])), "content_hit": content,
                "abstained": abstained, "answer_tokens": det.get("answer_tokens"), "date_gold": bool(det.get("date_gold")),
                "date_anchor_only": bool(det.get("date_anchor_ok")) and not success and bool(det.get("date_gold")),
                "recall": recall, "mrr": mrr, "precision": prec, "first_gold_rank": first_rank,
                "evidence_available": evidence, "gold_text_in_context": ctx_gold, "evidence_age": age_bucket(frac),
                "taxonomy": tax, "scoring_version": det.get("scoring_version", "v1"), "run_ms": run_ms})
    return rows


def summarize(rs: list[dict]) -> dict:
    n = len(rs)
    k = sum(r["success"] for r in rs)
    lo, hi = wilson(k, n)
    ev = [r for r in rs if r["evidence_available"]]
    return {"n": n, "success": k / n if n else None, "ci": (lo, hi), "f1": mean(r["f1"] for r in rs),
            "lenient": mean(r["success_lenient"] for r in rs), "content_hit": mean(r["content_hit"] for r in rs),
            "abstain": mean(r["abstained"] for r in rs), "answer_tokens": mean(r["answer_tokens"] for r in rs),
            "recall": mean(r["recall"] for r in rs), "mrr": mean(r["mrr"] for r in rs),
            "evidence_rate": mean(r["evidence_available"] for r in rs),
            "reader_skill": mean(r["success"] for r in ev) if ev else None, "n_evidence": len(ev),
            "success_no_evidence": mean(r["success"] for r in rs if not r["evidence_available"])}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("root", help="run folder, e.g. outputs/<benchmark>__<variant>__<timestamp>")
    ap.add_argument("--focus", nargs="*", default=["rag", "episodic"], help="pair shown first in comparisons")
    args = ap.parse_args()
    root = Path(args.root)
    rows = collect(root)
    if not rows:
        sys.exit("no evaluated LoCoMo runs found")
    strategies = sorted({r["strategy"] for r in rows},
                        key=lambda s: (args.focus.index(s) if s in args.focus else len(args.focus), s))
    sessions = sorted({r["session"] for r in rows})
    versions = Counter(r["scoring_version"] for r in rows)
    by = {s: [r for r in rows if r["strategy"] == s] for s in strategies}
    out: list[str] = []
    p = out.append
    result: dict = {"strategies": strategies, "windows": len(sessions)}

    p("== COVERAGE ==")
    p(f"windows={len(sessions)}  questions/strategy={ {s: len(v) for s, v in by.items()} }  scoring={dict(versions)}")
    if set(versions) != {"v2_strict"}:
        p("WARNING: some runs use an older scorer - run scripts/rescore_locomo.py first.")
    if len(sessions) < 10:
        p(f"CAUTION: only {len(sessions)} windows. Questions inside a window are correlated, so treat everything "
          "below as directional; confidence intervals are per-question and optimistic.")

    S = {s: summarize(by[s]) for s in strategies}
    result["overall"] = S
    p("\n== 1. HEADLINE (all strategies, same questions) ==")
    p("strategy | n | strict success [95% CI] | strict F1 | lenient success | inflation | content-hit | abstain | ans tokens")
    for s in strategies:
        m = S[s]
        p(f"{s} | {m['n']} | {fmt(m['success'])} [{m['ci'][0]:.2f}-{m['ci'][1]:.2f}] | {fmt(m['f1'])} | {fmt(m['lenient'])} | "
          f"{fmt((m['lenient'] or 0) - (m['success'] or 0))} | {fmt(m['content_hit'])} | {fmt(m['abstain'])} | {fmt(m['answer_tokens'], 1)}")
    p("  inflation = lenient (old F1>=0.5) minus strict success; content-hit = gold content present regardless of verbosity.")

    p("\n== 2. WHERE IT BREAKS: coverage x reader skill ==")
    p("strategy | evidence available | P(correct | evidence) | P(correct | no evidence) | retrieval recall | MRR")
    for s in strategies:
        m = S[s]
        p(f"{s} | {fmt(m['evidence_rate'])} (n={m['n_evidence']}) | {fmt(m['reader_skill'])} | {fmt(m['success_no_evidence'])} | "
          f"{fmt(m['recall'])} | {fmt(m['mrr'])}")
    p("  coverage low -> memory/retrieval is the weakness; reader skill low -> the generator (0.5B model) is the weakness.")

    p("\n== 3. FAILURE TAXONOMY (share of questions) ==")
    p("strategy | " + " | ".join(TAXONOMY))
    result["taxonomy"] = {}
    for s in strategies:
        c = Counter(r["taxonomy"] for r in by[s])
        result["taxonomy"][s] = dict(c)
        p(f"{s} | " + " | ".join(f"{c[t] / len(by[s]):.2f}" for t in TAXONOMY))
    for t, desc in TAXONOMY.items():
        p(f"  {t}: {desc}")

    p("\n== 4. BY CATEGORY (strict success, n) ==")
    cats = sorted({r["category"] for r in rows})
    p("category | " + " | ".join(strategies))
    for c in cats:
        cells = []
        for s in strategies:
            rs = [r for r in by[s] if r["category"] == c]
            cells.append(f"{fmt(mean(r['success'] for r in rs))} (n={len(rs)})")
        p(f"{c} | " + " | ".join(cells))
    dg = [r for r in rows if r["date_gold"]]
    if dg:
        p("date questions: " + ", ".join(
            f"{s} exact={fmt(mean(r['success'] for r in dg if r['strategy'] == s))} "
            f"right-date-wrong-qualifier={fmt(mean(r['date_anchor_only'] for r in dg if r['strategy'] == s))}"
            for s in strategies))

    p("\n== 5. BY EVIDENCE AGE (distance of the gold turn from the question; recency-bias check) ==")
    ages = ["recent", "middle", "old", "no_evidence"]
    p("age | " + " | ".join(f"{s}: success / evidence" for s in strategies))
    for a in ages:
        cells = []
        for s in strategies:
            rs = [r for r in by[s] if r["evidence_age"] == a]
            cells.append(f"{fmt(mean(r['success'] for r in rs))} / {fmt(mean(r['evidence_available'] for r in rs))} (n={len(rs)})")
        p(f"{a} | " + " | ".join(cells))

    p("\n== 6. PAIRED COMPARISON (same question, same window) ==")
    key = lambda r: (r["session"], r["seed"], r["qid"])
    pairs = [(a, b) for i, a in enumerate(strategies) for b in strategies[i + 1:]]
    result["pairs"] = {}
    disagreements = []
    for a, b in pairs:
        A, B = {key(r): r for r in by[a]}, {key(r): r for r in by[b]}
        common = sorted(set(A) & set(B))
        both = sum(A[k]["success"] and B[k]["success"] for k in common)
        only_a = sum(A[k]["success"] and not B[k]["success"] for k in common)
        only_b = sum(B[k]["success"] and not A[k]["success"] for k in common)
        neither = len(common) - both - only_a - only_b
        pv = sign_test_p(only_a, only_b)
        df = mean(A[k]["f1"] - B[k]["f1"] for k in common)
        verdict = ("no reliable difference" if pv > 0.10 else f"{a if only_a > only_b else b} better (p={pv:.3f})")
        p(f"{a} vs {b}: both={both} only-{a}={only_a} only-{b}={only_b} neither={neither} | sign-test p={pv:.3f} | "
          f"mean F1 diff ({a}-{b})={fmt(df, 3)} -> {verdict}")
        result["pairs"][f"{a}__{b}"] = {"both": both, "only_a": only_a, "only_b": only_b, "neither": neither, "p": pv,
                                        "f1_diff": df, "verdict": verdict}
        if (a, b) == tuple(args.focus[:2]) or (a, b) == tuple(args.focus[:2][::-1]):
            for k in common:
                if A[k]["success"] != B[k]["success"]:
                    disagreements.append((k, A[k], B[k], a, b))
    if disagreements:
        p(f"\n-- questions where {disagreements[0][3]} and {disagreements[0][4]} disagree (read these to see why) --")
        for k, x, y, a, b in disagreements[:14]:
            p(f"{k[0].split('_')[-1]} {k[2]} [{x['category']}] gold={x['gold'][:40]!r}")
            p(f"    {a}: {'OK ' if x['success'] else 'BAD'} {x['answer'][:80]!r} (evidence={x['evidence_available']})")
            p(f"    {b}: {'OK ' if y['success'] else 'BAD'} {y['answer'][:80]!r} (evidence={y['evidence_available']})")

    p("\n== 7. STRENGTHS AND WEAKNESSES (automatic, from the tables above) ==")
    metrics = [("strict success", "success", True), ("strict F1", "f1", True), ("content-hit", "content_hit", True),
               ("evidence coverage", "evidence_rate", True), ("reader skill (given evidence)", "reader_skill", True),
               ("abstain rate", "abstain", False)]
    sw: dict[str, dict] = {s: {"strengths": [], "weaknesses": []} for s in strategies}
    for label, k, higher in metrics:
        vals = {s: S[s][k] for s in strategies if S[s][k] is not None}
        if len(vals) < 2:
            continue
        order = sorted(vals, key=lambda s: vals[s], reverse=higher)
        best, worst = order[0], order[-1]
        if abs(vals[best] - vals[worst]) >= 0.10:
            sw[best]["strengths"].append(f"best {label} ({fmt(vals[best])} vs {fmt(vals[worst])} for {worst})")
            sw[worst]["weaknesses"].append(f"worst {label} ({fmt(vals[worst])} vs {fmt(vals[best])} for {best})")
    for c in cats:
        vals = {}
        for s in strategies:
            rs = [r for r in by[s] if r["category"] == c]
            if len(rs) >= 3:
                vals[s] = mean(r["success"] for r in rs)
        if len(vals) >= 2:
            best, worst = max(vals, key=vals.get), min(vals, key=vals.get)
            if vals[best] - vals[worst] >= 0.2:
                sw[best]["strengths"].append(f"{c} questions ({fmt(vals[best])} vs {fmt(vals[worst])} for {worst})")
                sw[worst]["weaknesses"].append(f"{c} questions ({fmt(vals[worst])} vs {fmt(vals[best])} for {best})")
    for s in strategies:
        tx = Counter(r["taxonomy"] for r in by[s])
        wrong = {t: v for t, v in tx.items() if t != "CORRECT"}
        if wrong:
            t, v = max(wrong.items(), key=lambda kv: kv[1])
            sw[s]["weaknesses"].append(f"most common failure: {t} ({v / len(by[s]):.0%} of questions)")
        p(f"{s}:")
        for x in sw[s]["strengths"] or ["(no metric clearly ahead)"]:
            p(f"   + {x}")
        for x in sw[s]["weaknesses"] or ["(none flagged)"]:
            p(f"   - {x}")
    result["strengths_weaknesses"] = sw
    p("\nNote: a gap smaller than the paired sign-test threshold in section 6 should not be reported as a win.")

    text = "\n".join(out)
    print(text)
    (root / "analysis_locomo.txt").write_text(text)
    with open(root / "analysis_locomo.json", "w") as f:
        json.dump(result, f, indent=2, default=str)
    with open(root / "analysis_questions.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"\n[saved {root / 'analysis_locomo.txt'}, analysis_locomo.json, analysis_questions.csv]")


if __name__ == "__main__":
    main()
