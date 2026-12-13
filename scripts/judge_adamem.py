#!/usr/bin/env python
"""Offline AdaMem judge (0-5 scores) over saved run folders. Never writes inside the run roots.

    python scripts/judge_adamem.py --root full_benchmark_runs/<run> --strategies rag episodic [mem1] \
        --model AtlaAI/Selene-1-Mini-Llama-3.1-8B --quant 4bit --batch-size 8 [--shard 0/2] [--limit N]
    python scripts/judge_adamem.py ... --dry-run | --mock
    python scripts/judge_adamem.py ... --merge
    python scripts/judge_adamem.py ... --export-calibration 100
    python scripts/judge_adamem.py ... --score-calibration labeled.csv

Standalone on Kaggle: copy scripts/judge_adamem.py, scripts/judge_locomo.py, evaluator/ (locomo_judge.py, adamem_judge.py,
judge_stats.py, locomo_metrics.py, judge_prompts/) and configs/adamem_judge_cutoffs_v1.yaml next to a copy of the run root.
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import statistics
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Optional

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import judge_locomo as jl  # noqa: E402
from evaluator import adamem_judge as aj  # noqa: E402
from evaluator import judge_stats as stats  # noqa: E402
from evaluator import locomo_judge as lj  # noqa: E402

SELENE = jl.SELENE


# --------------------------------------------------------------------------- dry run

def dry_run(items: list[dict], excluded: list[dict], prompts: lj.PromptSet, settings: lj.Settings,
            strategies: list[str]) -> dict[str, Any]:
    per: dict[str, Optional[dict]] = {}
    budget = settings.limits["ctx_token_budget"]
    for s in strategies:
        sub = [i for i in items if i["strategy"] == s]
        if not sub:
            per[s] = None
            continue
        a_tok, c_tok, trunc, rejected = [], [], 0, 0
        for i in sub:
            if not i["skip_reason"]:
                a_tok.append(lj.approx_tokens(aj.build_answer_prompt(i, prompts)))
            if i["memory_category"] in aj.REJECTION_CATEGORIES:
                rejected += 1
                continue
            p, meta = aj.build_context_prompt(i, prompts, budget)
            c_tok.append(lj.approx_tokens(p))
            trunc += meta["truncated"]
        per[s] = {"tasks": len(sub), "source_sessions": len({i["source_session_id"] for i in sub}),
                  "by_category": dict(sorted(Counter(i["memory_category"] for i in sub).items())),
                  "skipped": dict(Counter(i["skip_reason"] for i in sub if i["skip_reason"])),
                  "answer_calls": len(a_tok), "ctx_calls": len(c_tok), "ctx_skipped_rejection": rejected,
                  "ctx_truncated": trunc,
                  "answer_prompt_tokens": {"mean": statistics.mean(a_tok) if a_tok else None, "max": max(a_tok, default=None)},
                  "ctx_prompt_tokens": {"mean": statistics.mean(c_tok) if c_tok else None, "max": max(c_tok, default=None)}}
    total = sum(v["answer_calls"] + v["ctx_calls"] for v in per.values() if v)
    return {"per_strategy": per, "total_calls": total, "excluded_runs": len(excluded),
            "token_estimate": "words*1.3 (no tokenizer loaded)"}


def print_dry_run(d: dict) -> None:
    def fmt(x):
        return "n/a" if x is None else f"{x:.0f}"
    print("[dry-run] no model loaded, nothing written")
    for s, v in d["per_strategy"].items():
        if v is None:
            print(f"  {s}: n/a: no run")
            continue
        print(f"  {s}: tasks={v['tasks']} source_sessions={v['source_sessions']} skipped={v['skipped']} "
              f"calls(answer/ctx)={v['answer_calls']}/{v['ctx_calls']} ctx_skipped_rejection={v['ctx_skipped_rejection']} "
              f"ctx_truncated={v['ctx_truncated']}\n      categories={v['by_category']}\n"
              f"      answer prompt tokens mean={fmt(v['answer_prompt_tokens']['mean'])} max={v['answer_prompt_tokens']['max']}"
              f" | ctx prompt tokens mean={fmt(v['ctx_prompt_tokens']['mean'])} max={v['ctx_prompt_tokens']['max']}")
    print(f"  total judge calls: {d['total_calls']}  excluded runs: {d['excluded_runs']}  ({d['token_estimate']})")


# --------------------------------------------------------------------------- merge / calibration

def merge_shards(out_dir: Path) -> dict:
    info = jl.merge_shards(out_dir)
    recs = jl.load_judged(out_dir)
    info["ctx_skipped_by_reason"] = dict(Counter(r["ctx_skip_reason"] for r in recs if r.get("ctx_skip_reason")))
    (out_dir / "run_info.json").write_text(json.dumps(info, indent=2, ensure_ascii=False), encoding="utf-8")
    return info


def export_calibration(out_dir: Path, n: int, seed: int) -> Path:
    recs = jl.load_judged(out_dir)
    strata: dict[tuple, list[dict]] = defaultdict(list)
    for r in recs:
        strata[(r["memory_category"], r["strategy"], jl._band(r))].append(r)
    rng = random.Random(seed)
    for k in strata:
        rng.shuffle(strata[k])
    keys, picked = sorted(strata, key=str), []
    while len(picked) < min(n, len(recs)):
        for k in keys:
            if strata[k] and len(picked) < n:
                picked.append(strata[k].pop())
    rng.shuffle(picked)
    cal = out_dir / "calibration"
    cal.mkdir(parents=True, exist_ok=True)
    with (cal / f"calibration_{n}.csv").open("w", newline="", encoding="utf-8") as f, \
            (cal / "calibration_key.csv").open("w", newline="", encoding="utf-8") as g:
        w, k = csv.writer(f), csv.writer(g)
        w.writerow(["cal_id", "memory_category", "difficulty", "question", "gold", "gold_short", "expected_reasoning",
                    "outdated_facts", "answer", "context", "human_score", "human_ctx_score"])
        k.writerow(["cal_id", "item_id", "strategy", "memory_category", "judge_answer_score", "judge_ctx_score",
                    "deterministic_correct"])
        for i, r in enumerate(picked, 1):
            cid = f"c{i:04d}"
            ctx = "\n".join(f"[{a}] {t}" for a, t in r.get("ctx_excerpts", []))
            w.writerow([cid, r["memory_category"], r["difficulty"], r["question"], r["gold"],
                        json.dumps(r["gold_short"], ensure_ascii=False), r["expected_reasoning"] or "",
                        "; ".join(r["obsolete_facts"]), r["extracted_answer"], ctx, "", ""])
            k.writerow([cid, r["item_id"], r["strategy"], r["memory_category"], r["answer_score"], r["ctx_score"],
                        r["deterministic_correct"]])
    return cal / f"calibration_{n}.csv"


def score_calibration(labeled: Path, key_path: Path, settings: lj.Settings) -> tuple[dict, str]:
    key = {r["cal_id"]: r for r in csv.DictReader(key_path.open(encoding="utf-8"))}
    rows = list(csv.DictReader(labeled.open(encoding="utf-8")))
    report: dict[str, Any] = {}
    lines = [f"calibration: {len(rows)} rows in {labeled.name}"]
    fmt = lambda x: "n/a" if x is None else f"{x:.3f}"
    for name, col, jcol, cls in (("answer", "human_score", "judge_answer_score", lj.answer_class),
                                 ("context", "human_ctx_score", "judge_ctx_score", lj.ctx_class)):
        pairs = []
        for r in rows:
            h, j = jl._int(r[col]), jl._opt_int(key[r["cal_id"]][jcol])
            if h is not None and j is not None:
                pairs.append((r, h, j))
        hs, js = [p[1] for p in pairs], [p[2] for p in pairs]
        ag = stats.agreement(hs, js)
        rep = {**ag, "qwk": stats.weighted_kappa(hs, js), "spearman": stats.spearman(hs, js),
               "confusion_human_rows_judge_cols": stats.confusion(hs, js) if pairs else None,
               "class_agreement": (sum(cls(h, settings) == cls(j, settings) for h, j in zip(hs, js)) / len(hs)) if hs else None}
        per_cat: dict[str, dict] = {}
        for cat in sorted({p[0]["memory_category"] for p in pairs}):
            sub = [(h, j) for r, h, j in pairs if r["memory_category"] == cat]
            per_cat[cat] = {"n": len(sub), "exact": stats.agreement([h for h, _ in sub], [j for _, j in sub])["exact"]}
        rep["by_category"] = per_cat
        if name == "answer":
            det = [(h, j, key[r["cal_id"]]["deterministic_correct"]) for r, h, j in pairs
                   if key[r["cal_id"]]["deterministic_correct"] in ("True", "False")]
            lo = settings.data["answer"]["correct_min"]
            hb = [int(h >= lo) for h, _, _ in det]
            jb = [int(j >= lo) for _, j, _ in det]
            db = [int(d == "True") for _, _, d in det]
            rep["vs_deterministic"] = {
                "n": len(det),
                "human_vs_deterministic": {"agreement": stats.agreement(hb, db)["exact"], "kappa": stats.weighted_kappa(hb, db, (0, 1))},
                "judge_vs_deterministic": {"agreement": stats.agreement(jb, db)["exact"], "kappa": stats.weighted_kappa(jb, db, (0, 1))}}
            big = sorted(pairs, key=lambda p: -abs(p[1] - p[2]))[:10]
            rep["largest_disagreements"] = [{"cal_id": p[0]["cal_id"], "category": p[0]["memory_category"],
                                             "question": p[0]["question"], "gold": p[0]["gold"], "answer": p[0]["answer"],
                                             "human": p[1], "judge": p[2]} for p in big]
        report[name] = rep
        lines.append(f"[{name}] n={ag['n']} exact={fmt(ag['exact'])} within_one={fmt(ag['within_one'])} qwk={fmt(rep['qwk'])} "
                     f"spearman={fmt(rep['spearman'])} class_agreement={fmt(rep['class_agreement'])}")
        lines.append("  by category (n, exact): " + ", ".join(f"{c}={v['n']}/{fmt(v['exact'])}" for c, v in per_cat.items()))
        if pairs:
            lines.append("  confusion (rows=human 0..5, cols=judge 0..5):")
            lines += ["   " + " ".join(f"{v:3d}" for v in row) for row in rep["confusion_human_rows_judge_cols"]]
        if name == "answer":
            vd = rep["vs_deterministic"]
            lines.append(f"  binary (>= {lo}) vs deterministic scorer, n={vd['n']}: "
                         f"human agreement={fmt(vd['human_vs_deterministic']['agreement'])} kappa={fmt(vd['human_vs_deterministic']['kappa'])}"
                         f" | judge agreement={fmt(vd['judge_vs_deterministic']['agreement'])} kappa={fmt(vd['judge_vs_deterministic']['kappa'])}")
            lines.append("  largest disagreements:")
            lines += [f"   {d['cal_id']} [{d['category']}]: human={d['human']} judge={d['judge']} | Q: {d['question']} | "
                      f"gold: {d['gold']} | answer: {d['answer']}" for d in rep["largest_disagreements"]]
    return report, "\n".join(lines)


# --------------------------------------------------------------------------- main

def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", action="append", required=True, type=Path, help="run root, raw/adamem dir or session folder")
    ap.add_argument("--strategies", nargs="+", default=["rag", "episodic", "mem1"])
    ap.add_argument("--out", type=Path, default=None, help="default: <first root parent>/_judge_outputs")
    ap.add_argument("--model", default=SELENE)
    ap.add_argument("--revision", default=None)
    ap.add_argument("--quant", choices=["4bit", "fp16"], default="4bit")
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--shard", default=None, help="i/n")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--mock", action="store_true")
    ap.add_argument("--merge", action="store_true")
    ap.add_argument("--export-calibration", type=int, default=None, metavar="N")
    ap.add_argument("--score-calibration", type=Path, default=None, metavar="labeled.csv")
    ap.add_argument("--calibration-key", type=Path, default=None)
    ap.add_argument("--calibration-seed", type=int, default=1337)
    ap.add_argument("--judge-dir", type=Path, default=None, help="use this judge output folder instead of the derived name")
    ap.add_argument("--prompts", choices=sorted(aj.PROMPT_FILES), default="v1", help="judge prompt version")
    ap.add_argument("--calls", choices=["both", "answer", "ctx"], default="both", help="which judge calls to run")
    ap.add_argument("--cutoffs", type=Path, default=aj.DEFAULT_CUTOFFS)
    args = ap.parse_args(argv)

    settings, prompts = aj.Settings.load(args.cutoffs), aj.load_prompts(args.prompts)
    tag = "mock-judge" if args.mock else jl._tag(args.model)
    base = args.out if args.out else args.root[0].parent / "_judge_outputs"
    out_dir = base / f"adamem_judge_{tag}_{prompts.version}"
    if args.judge_dir:
        out_dir = args.judge_dir
    lj.assert_outside(out_dir, args.root)

    if args.merge:
        info = merge_shards(out_dir)
        print(f"[merge] {info['counts']['items']} items -> {out_dir / 'items.jsonl'}")
        return 0
    if args.export_calibration:
        print(f"[calibration] wrote {export_calibration(out_dir, args.export_calibration, args.calibration_seed)}")
        return 0
    if args.score_calibration:
        report, text = score_calibration(args.score_calibration,
                                         args.calibration_key or out_dir / "calibration" / "calibration_key.csv", settings)
        (out_dir / "calibration").mkdir(parents=True, exist_ok=True)
        (out_dir / "calibration" / "calibration_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        (out_dir / "calibration" / "calibration_report.txt").write_text(text, encoding="utf-8")
        print(text)
        return 0

    items, excluded = aj.collect_items_report(args.root, args.strategies)
    dup = [k for k, v in Counter(i["item_id"] for i in items).items() if v > 1]
    if dup:
        raise SystemExit(f"duplicate item ids across --root values (pilot and full share session ids): {dup[:3]}")
    shard = lj.parse_shard(args.shard) if args.shard else None
    items = lj.select_shard(items, shard)
    if args.limit:
        items = items[:args.limit]
    if args.dry_run:
        print_dry_run(dry_run(items, excluded, prompts, settings, args.strategies))
        return 0
    if not items:
        raise SystemExit("no items to judge")

    judge = aj.AdaMemMockJudge() if args.mock else jl.SeleneJudge(args.model, args.quant, args.revision)
    suffix = f".shard{shard[0]}of{shard[1]}" if shard else ""
    cache = aj.Cache(out_dir / f"cache{suffix}.jsonl")
    t0 = time.perf_counter()

    def progress(done: int, total: int) -> None:
        st = getattr(judge, "stats", None)
        tps = f" {st['generated_tokens'] / st['seconds']:.1f} tok/s" if st and st["seconds"] else ""
        print(f"[judge] {done}/{total} calls {time.perf_counter() - t0:.0f}s{tps}", file=sys.stderr, flush=True)

    results = aj.judge_items(items, judge, prompts, settings, cache, args.batch_size, progress,
                             aj.CALLS if args.calls == "both" else (args.calls,))
    extra = {"roots": [str(r) for r in args.root], "shard": args.shard, "limit": args.limit,
             "strategies": args.strategies, "excluded_runs": len(excluded),
             "ctx_skipped_by_reason": dict(Counter(r["ctx_skip_reason"] for r in results if r["ctx_skip_reason"])),
             "seconds": round(time.perf_counter() - t0, 1), "judge_stats": getattr(judge, "stats", None),
             "gpu": judge.gpu_info() if hasattr(judge, "gpu_info") else []}
    info = lj.build_run_info(results, judge, prompts, settings, " ".join(sys.argv), extra)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"items{suffix}.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in results),
                                                  encoding="utf-8")
    (out_dir / f"run_info{suffix}.json").write_text(json.dumps(info, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[judge] {len(results)} items -> {out_dir}  answer hist={info['answer_score_histogram']} "
          f"ctx hist={info['ctx_score_histogram']} parse_failed={info['counts']['parse_failed_calls']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
