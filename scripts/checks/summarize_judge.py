"""Summarize llm_judge outputs per benchmark and strategy, on items common to every strategy.

    python scripts/checks/summarize_judge.py outputs/judge/*_judge_claude-haiku-5-5_*

Checks per folder: every item has a judged (or skipped) answer call, no parse failures, the
backend mix. Then compares strategies only on (session, turn) pairs present for all of them
(AMA: RAG/Episodic have 59 episodes, MEM1 66). Writes
outputs/checks/judge_summary__<timestamp>.md.
"""
from __future__ import annotations

import argparse
import json
import statistics
import time
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ORDER = ["rag", "episodic", "mem1"]


def load(d: Path) -> list[dict]:
    return [json.loads(l) for l in (d / "items.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]


def pct(n: int, d: int) -> str:
    return f"{100 * n / d:.1f}%" if d else "-"


def mean(xs) -> str:
    xs = [x for x in xs if x is not None]
    return f"{statistics.mean(xs):.2f}" if xs else "-"


def det_success(r: dict):
    for k in ("deterministic_correct", "strict_success", "success", "proxy_score"):
        if r.get(k) is not None:
            v = r[k]
            return float(v) if not isinstance(v, bool) else float(v)
    return None


def summarize(d: Path, out: list[str]) -> None:
    recs = load(d)
    info = json.loads((d / "run_info.json").read_text(encoding="utf-8"))
    bench = info.get("benchmark") or d.name.split("_")[0]
    binary = info.get("cutoffs_version") == "ama_judge_haiku_v1"   # v1: yes/no; v2 is graded 0-5
    out.append(f"## {bench} — `{d.name}`\n")
    status = Counter(s for r in recs for s in r["parse_status"].values())
    out.append(f"- items {len(recs)}, calls by status {dict(status)}, by backend {info['answers_by_backend']}, "
               f"judge `{info['judge_model']}` via {info['backend']}, prompts `{info['prompt_version']}`, "
               f"{info.get('seconds')} s")
    bad = [r["item_id"] for r in recs if r["answer_score"] is None]
    out.append(f"- items without an answer score: {len(bad)} {bad[:3]}")
    by = defaultdict(dict)
    for r in recs:
        by[r["strategy"]][(r["session_id"], r["turn_id"])] = r
    strategies = [s for s in ORDER if s in by] + sorted(set(by) - set(ORDER))
    common = set.intersection(*(set(v) for v in by.values()))
    out.append(f"- per strategy items: " + ", ".join(f"{s}={len(by[s])}" for s in strategies)
               + f"; common to all: {len(common)}\n")
    if binary:
        out.append("| strategy | n | judge yes | proxy (deterministic) |\n|---|---|---|---|")
    else:
        out.append("| strategy | n | mean answer (0-5) | correct (≥4) | partial (2-3) | abstain/skip | outdated fact | "
                   "deterministic | mean ctx (0-5) | ctx answerable (≥4) |\n|---|---|---|---|---|---|---|---|---|---|")
    for s in strategies:
        rs = [by[s][k] for k in sorted(common)]
        n = len(rs)
        cls = Counter(r["answer_class"] for r in rs)
        det = [det_success(r) for r in rs]
        det = [x for x in det if x is not None]
        detv = f"{100 * statistics.mean(det):.1f}%" if det else "-"
        if binary:
            out.append(f"| {s} | {n} | {pct(cls['correct'], n)} | {detv} |")
            continue
        skip = sum(1 for r in rs if r.get("skip_reason"))
        outd = sum(1 for r in rs if r.get("uses_outdated_fact"))
        ctx = [r.get("ctx_score") for r in rs]
        ans = sum(1 for r in rs if r.get("ctx_class") == "answerable")
        nctx = sum(1 for c in ctx if c is not None)
        out.append(f"| {s} | {n} | {mean(r['answer_score'] for r in rs)} | {pct(cls['correct'], n)} | "
                   f"{pct(cls['partial'], n)} | {pct(skip, n)} | {pct(outd, n) if bench in ('adamem', 'mab') else '-'} | "
                   f"{detv} | {mean(ctx)} | {pct(ans, nctx)} |")
    cat_key = {"locomo": "category_id", "adamem": "memory_category", "mab": "subset", "ama": "task_type"}.get(bench)
    if cat_key:
        out.append(f"\nCorrect rate by `{cat_key}` (common items):\n")
        cats = sorted({str(by[strategies[0]][k].get(cat_key)) for k in common})
        out.append("| " + cat_key + " | n | " + " | ".join(strategies) + " |\n|---|---|" + "---|" * len(strategies))
        for c in cats:
            keys = [k for k in common if str(by[strategies[0]][k].get(cat_key)) == c]
            cells = [pct(sum(by[s][k]["answer_class"] == "correct" for k in keys), len(keys)) for s in strategies]
            out.append(f"| {c} | {len(keys)} | " + " | ".join(cells) + " |")
    out.append("")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("dirs", nargs="+", type=Path)
    args = ap.parse_args()
    out = ["# Haiku judge summary", "",
           f"Generated {time.strftime('%Y-%m-%d %H:%M:%S')}. Real runs (Qwen2.5-7B agents; MEM1 = run-04 fine-tune), "
           "scored offline by the LLM judge; compared only on items common to all strategies.",
           "Answer classes: correct ≥4, partial 2-3 (AMA: binary yes/no). 'deterministic' is the run's own metric "
           "(AdaMem deterministic_correct, LoCoMo strict success, MAB substring match, AMA proxy).", ""]
    for d in args.dirs:
        summarize(d, out)
    path = ROOT / "outputs" / "checks" / f"judge_summary__{time.strftime('%Y%m%d-%H%M%S')}.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(out) + "\n", encoding="utf-8")
    print(path)


if __name__ == "__main__":
    main()
