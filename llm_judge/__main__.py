"""Offline LLM judge over saved run folders (never writes inside them).

    python -m llm_judge run <locomo|adamem|mab|ama> --root RUN_ROOT [--root ...] \\
        [--strategies rag episodic mem1] --backend claude_cli|api|handoff|mock \\
        [--out outputs/judge] [--prompts V] [--calls both|answer|ctx] [--sample N] [--limit N] \\
        [--effort low|medium|high] [--workers N] [--batch-size N] [--dry-run]
    python -m llm_judge status --dir OUTPUT_DIR          # cache and handoff progress
    python -m llm_judge agent-prompts --dir OUTPUT_DIR   # one subagent prompt per pending batch

Output: <out>/<benchmark>_judge_<model>_<prompt version>/{items.jsonl, run_info.json, cache.jsonl}
(items and run info in the bundle's record format). The cache is shared by all backends, so a run
can be continued with another backend; ``--sample N`` judges a fixed, deterministic subset (a pilot)
whose answers are reused by the full run.

handoff: the run imports results/*.jsonl, then writes the requests still missing to
handoff/batches/ and exits with code 3; answer them with subagents (README in that folder), then
run the same command again. When nothing is missing it writes items.jsonl like any backend.
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Optional

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from llm_judge import adamem, ama, backends, core, locomo, mab  # noqa: E402

BENCHMARKS = {"locomo": locomo, "adamem": adamem, "mab": mab, "ama": ama}
PENDING_EXIT = 3


def _tag(model: str) -> str:
    return model.split("/")[-1].lower()


def out_dir_for(args, mod, prompts: core.PromptSet, model_id: str) -> Path:
    if args.judge_dir:
        return args.judge_dir
    return args.out / f"{mod.NAME}_judge_{_tag(model_id)}_{args.prompts or mod.DEFAULT_PROMPTS}"


def make_judge(args, mod, out_dir: Path, settings: core.Settings):
    if args.backend == "mock":
        return mod.MockJudge()
    if args.backend == "api":
        return backends.AnthropicJudge(args.model, args.effort, settings.limits["max_tokens"], args.workers)
    if args.backend == "claude_cli":
        return backends.ClaudeCLIJudge(args.cli_model, args.effort, args.workers)
    return backends.HandoffJudge(out_dir / "handoff", args.model, args.handoff_batch)


def dry_run(items: list[dict], excluded: list[dict], mod, prompts: core.PromptSet, settings: core.Settings,
            calls: tuple[str, ...]) -> None:
    """Counts calls and prompt sizes per strategy; no model, nothing written."""
    judge = mod.MockJudge()
    print(f"[dry-run] {mod.NAME}: {len(items)} items, {len(excluded)} excluded runs "
          f"(token estimate words*1.3)")
    for s in sorted({i["strategy"] for i in items}):
        sub = [i for i in items if i["strategy"] == s]
        res = mod.judge_items(sub, judge, prompts, settings, core.Cache(), calls=calls)
        a = [core.approx_tokens(r.prompt) for r in _requests(mod, sub, prompts, settings, calls, "answer")]
        c = [core.approx_tokens(r.prompt) for r in _requests(mod, sub, prompts, settings, calls, "ctx")]
        trunc = sum(bool(r.get("ctx_truncated")) for r in res)
        print(f"  {s}: items={len(sub)} skipped={dict(Counter(i['skip_reason'] for i in sub if i['skip_reason']))} "
              f"calls answer/ctx={len(a)}/{len(c)} ctx_truncated={trunc}\n"
              f"      answer prompt tokens mean={statistics.mean(a) if a else 0:.0f} max={max(a, default=0)}"
              f" | ctx prompt tokens mean={statistics.mean(c) if c else 0:.0f} max={max(c, default=0)}")


def _requests(mod, items, prompts, settings, calls, which):
    """The requests one call type would send (rebuilt with a recording judge)."""
    class Recorder(mod.MockJudge):
        def __init__(self):
            self.seen = []

        def generate(self, requests):
            self.seen += requests
            return super().generate(requests)
    rec = Recorder()
    if which in calls:
        mod.judge_items(items, rec, prompts, settings, core.Cache(), calls=(which,))
    return rec.seen


def cmd_run(args) -> int:
    mod = BENCHMARKS[args.benchmark]
    version = args.prompts or mod.DEFAULT_PROMPTS
    settings = core.Settings.load(args.cutoffs or getattr(mod, "CUTOFFS", {}).get(version) or mod.DEFAULT_CUTOFFS)
    prompts = mod.load_prompts(version)
    parse = mod.parser_for(prompts) if hasattr(mod, "parser_for") else mod.parse
    calls = mod.CALLS if args.calls == "both" else tuple(c for c in (args.calls,) if c in mod.CALLS)
    items, excluded = mod.collect_items_report(args.root, args.strategies)
    dup = [k for k, v in Counter(i["item_id"] for i in items).items() if v > 1]
    if dup:
        raise SystemExit(f"duplicate item ids across --root values: {dup[:3]}")
    items = core.sample_items(items, args.sample)
    if args.limit:
        items = items[:args.limit]
    if args.dry_run:
        dry_run(items, excluded, mod, prompts, settings, calls)
        return 0
    if not items:
        raise SystemExit("no items to judge")

    model_id = "mock-judge" if args.backend == "mock" else backends.CLI_ALIASES.get(args.model, args.model)
    out_dir = out_dir_for(args, mod, prompts, model_id)
    core.assert_outside(out_dir, args.root)
    out_dir.mkdir(parents=True, exist_ok=True)
    judge = make_judge(args, mod, out_dir, settings)
    cache = core.Cache(out_dir / "cache.jsonl")
    handoff = backends.HandoffJudge(out_dir / "handoff", model_id)
    imported = handoff.import_results(cache, parse)
    if imported["files"]:
        print(f"[handoff] imported {imported['imported']} answers from {imported['files']} result files "
              f"(unparsed {imported['unparsed']}, unknown keys {imported['unknown']})")
    t0 = time.perf_counter()

    def progress(done: int, total: int) -> None:
        print(f"[judge] {done}/{total} calls {time.perf_counter() - t0:.0f}s", file=sys.stderr, flush=True)

    try:
        results = mod.judge_items(items, judge, prompts, settings, cache, args.batch_size, progress, calls)
    except core.PendingResults as p:
        print(f"[handoff] {p.pending} requests pending in {len(p.batches)} batches: {p.directory / 'batches'}\n"
              f"          answer them (python -m llm_judge agent-prompts --dir {out_dir}), then rerun this command")
        return PENDING_EXIT
    except backends.ClaudeCLIUsageLimit as exc:
        print(f"[claude_cli] usage limit reached, stopping; finished batches are cached: {exc}")
        return 2
    extra = {"benchmark": mod.NAME, "roots": [str(r) for r in args.root], "strategies": args.strategies,
             "sample": args.sample, "limit": args.limit, "calls": list(calls), "excluded_runs": len(excluded),
             "excluded": excluded, "seconds": round(time.perf_counter() - t0, 1),
             "judge_stats": getattr(judge, "stats", None), "effort": getattr(judge, "effort", None)}
    if mod is adamem:
        extra["ctx_skipped_by_reason"] = dict(Counter(r["ctx_skip_reason"] for r in results if r.get("ctx_skip_reason")))
    info = core.build_run_info(results, judge, prompts, settings, " ".join(sys.argv), extra,
                               top=5 if settings.data["answer"]["correct_min"] > 1 else 1)
    suffix = f".sample{args.sample}" if args.sample else f".limit{args.limit}" if args.limit else ""
    if suffix:
        (out_dir / f"items{suffix}.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in results),
                                                      encoding="utf-8")
        (out_dir / f"run_info{suffix}.json").write_text(json.dumps(info, indent=2, ensure_ascii=False), encoding="utf-8")
    else:
        core.write_outputs(out_dir, results, info)
    print(f"[judge] {len(results)} items -> {out_dir} (items{suffix}.jsonl) answer hist={info['answer_score_histogram']} "
          f"ctx hist={info['ctx_score_histogram']} parse_failed={info['counts']['parse_failed_calls']} "
          f"by backend={info['answers_by_backend']}")
    return 0


def cmd_status(args) -> int:
    d = args.dir
    cache = core.Cache(d / "cache.jsonl")
    by = Counter((r.get("backend"), r.get("call")) for r in cache.data.values())
    print(f"{d}: {len(cache.data)} cached answers " + ", ".join(f"{b}/{c}={n}" for (b, c), n in sorted(by.items(), key=str)))
    batches = sorted((d / "handoff" / "batches").glob("*.jsonl")) if (d / "handoff" / "batches").is_dir() else []
    results = {p.stem for p in (d / "handoff" / "results").glob("*.jsonl")} if (d / "handoff" / "results").is_dir() else set()
    pending = [b for b in batches if b.stem not in results]
    lines = sum(len(b.read_text(encoding="utf-8").splitlines()) for b in pending)
    print(f"handoff: {len(batches)} batches exported, {len(results)} answered and not yet imported, "
          f"{len(pending)} waiting ({lines} requests)")
    return 0


def cmd_agent_prompts(args) -> int:
    h = backends.HandoffJudge(args.dir / "handoff")
    results = {p.stem for p in (args.dir / "handoff" / "results").glob("*.jsonl")}
    for b in sorted((args.dir / "handoff" / "batches").glob("*.jsonl")):
        if b.stem not in results:
            print(json.dumps({"batch": b.stem, "prompt": h.agent_prompt(b.stem)}, ensure_ascii=False))
    return 0


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m llm_judge", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="judge a benchmark")
    r.add_argument("benchmark", choices=sorted(BENCHMARKS))
    r.add_argument("--root", action="append", required=True, type=Path, help="run root, raw/<benchmark> dir or session")
    r.add_argument("--strategies", nargs="+", default=["rag", "episodic", "mem1"])
    r.add_argument("--backend", choices=["claude_cli", "api", "handoff", "mock"], default="claude_cli")
    r.add_argument("--model", default=backends.HAIKU, help="judge model id (api, handoff, cache key)")
    r.add_argument("--cli-model", default="haiku", help="claude_cli --model value")
    r.add_argument("--effort", default="medium", help="low|medium|high (api, claude_cli); '' to leave unset")
    r.add_argument("--workers", type=int, default=6, help="parallel calls (api, claude_cli)")
    r.add_argument("--batch-size", type=int, default=None, help="requests per cache write (default from config)")
    r.add_argument("--handoff-batch", type=int, default=20, help="requests per handoff batch file")
    r.add_argument("--out", type=Path, default=ROOT / "outputs" / "judge")
    r.add_argument("--judge-dir", type=Path, default=None, help="use this output folder instead of the derived name")
    r.add_argument("--prompts", default=None, help="prompt set version (default per benchmark)")
    r.add_argument("--cutoffs", type=Path, default=None)
    r.add_argument("--calls", choices=["both", "answer", "ctx"], default="both")
    r.add_argument("--sample", type=int, default=None, help="judge a deterministic subset of N items")
    r.add_argument("--limit", type=int, default=None)
    r.add_argument("--dry-run", action="store_true")
    r.set_defaults(func=cmd_run)
    s = sub.add_parser("status", help="cache and handoff progress of an output folder")
    s.add_argument("--dir", type=Path, required=True)
    s.set_defaults(func=cmd_status)
    p = sub.add_parser("agent-prompts", help="print one subagent prompt per pending handoff batch (JSONL)")
    p.add_argument("--dir", type=Path, required=True)
    p.set_defaults(func=cmd_agent_prompts)
    args = ap.parse_args(argv)
    if getattr(args, "effort", None) == "":
        args.effort = None
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
