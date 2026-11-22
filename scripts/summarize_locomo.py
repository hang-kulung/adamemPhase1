#!/usr/bin/env python
"""Print a compact summary of a LoCoMo run (also saved to <experiments_root>/summary_locomo.txt).

    python scripts/summarize_locomo.py                              # experiments_locomo_dev
    python scripts/summarize_locomo.py experiments_locomo_dev --datasets datasets_locomo_dev
Paste the output (or the .txt file) when asking for an analysis.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def load(p: Path, default=None):
    return json.load(open(p)) if p.exists() else default


def cut(x, n=60):
    return str(x).replace("\n", " ")[:n]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("root", nargs="?", default="experiments_locomo_dev")
    ap.add_argument("--datasets", default=None)
    args = ap.parse_args()
    root = Path(args.root)
    out: list[str] = []
    p = out.append

    runs = sorted((root / "raw").rglob("config.json"))
    p("== RUNS ==")
    p("session | strategy | status | success | F1 | scored | retr_recall | format_ok | total_s")
    for cfg in runs:
        d = cfg.parent
        m, st = load(d / "metrics.json", {}), load(d / "status.json", {})
        f = lambda v: "-" if v is None else f"{v:.2f}"
        p(f"{d.parent.parent.name} | {d.parent.name} | {st.get('status')} | {f(m.get('task_success_rate'))} | "
          f"{f(m.get('answer_accuracy'))} | {m.get('num_scored_turns')} | {f(m.get('retrieval_recall_mean'))} | "
          f"{f(m.get('format_ok_rate'))} | {f((m.get('total_ms') or 0) / 1000)}")
        if st.get("status") == "FAILED":
            p(f"   FAILED at {st.get('failed_at')}: {st.get('error_type')}: {cut(st.get('error'), 200)}")

    p("\n== PER-CATEGORY (success rate over questions) ==")
    for cfg in runs:
        d = cfg.parent
        bc = (load(d / "metrics.json", {}) or {}).get("by_category", {})
        if bc:
            p(f"{d.parent.parent.name} {d.parent.name}: " + ", ".join(f"{c}={v['success_rate']:.2f} (n={v['n']})" for c, v in bc.items()))

    p("\n== PER-QUESTION ==  (session | strategy | category | gold | extracted answer | F1 | gold evidence retrieved)")
    for cfg in runs:
        d = cfg.parent
        ev = (load(d / "evaluation.json", {}) or {}).get("turn_evals", [])
        conv = {c["turn_id"]: c for c in load(d / "conversation.json", [])}
        for e in ev:
            det = e.get("details") or {}
            rec = (e.get("retrieval") or {}).get("recall")
            p(f"{d.parent.parent.name} | {d.parent.name} | {e.get('category')} | gold={cut(conv[e['turn_id']].get('expected_answer'), 40)} | "
              f"ans={cut(det.get('extracted_answer', conv[e['turn_id']].get('response')), 70)} | F1={e['answer_accuracy']:.2f} | "
              f"recall={'-' if rec is None else f'{rec:.2f}'}")

    p("\n== MEM1 STATE ==  (state after the first ingest turn and at the end of each window)")
    for cfg in runs:
        d = cfg.parent
        if d.parent.name != "mem1":
            continue
        w = load(d / "writes.json", [])
        if w:
            ss = [x["strategy_specific"] for x in w]
            p(f"{d.parent.parent.name}: ingest writes={len(w)}, format_ok={sum(s.get('format_ok', False) for s in ss)}/{len(ss)}")
            p(f"   first : {cut(ss[0].get('is_state_after'), 160)!r}")
            p(f"   last  : {cut(ss[-1].get('is_state_after'), 160)!r}")
            if ss[0].get("format_ok") is False:
                p(f"   raw first response: {cut(next((c['response'] for c in load(d / 'conversation.json', []) if c['role'] == 'ingest'), ''), 200)!r}")

    p("\n== COMPARISONS ==")
    for c in sorted((root / "processed").rglob("*__comparison.json")):
        j = load(c)
        p(f"{j['session_id']}: winner={j['winner']} tied={j.get('tied')} failed={j.get('failed_runs')}")

    if args.datasets:
        p("\n== DATASETS ==")
        for name in ("read_mlp", "write_mlp", "importance_scorer"):
            meta = load(Path(args.datasets) / name / "metadata.json")
            if meta:
                keep = {k: v for k, v in meta.items() if k not in ("feature_names",)}
                p(f"{name}: {json.dumps(keep)[:500]}")

    text = "\n".join(out)
    print(text)
    (root / "summary_locomo.txt").write_text(text)
    print(f"\n[saved to {root / 'summary_locomo.txt'}]")


if __name__ == "__main__":
    main()