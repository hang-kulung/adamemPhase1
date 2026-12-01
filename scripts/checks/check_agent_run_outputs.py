#!/usr/bin/env python
"""Summarise agent benchmark run folders: scores, format health, and answers side by side.

    python scripts/checks/check_agent_run_outputs.py outputs/locomo__agents__<stamp> [more folders]

For each folder (one benchmark, written by scripts/run_agent_benchmarks.py) and each strategy run
under raw/<benchmark>/<session>/<strategy>/seed<seed>/ it reports:
  - model actually used (run_info.json runs.<strategy>) and run status;
  - task success / mean accuracy (the benchmark's own evaluator);
  - MEM1: ingest format_ok, state updates, stray output/tool call after </IS>, <IS> size over
    time, prompts over the 2,048-token training length, query format and tool calls;
  - RAG/Episodic: closed </output> tags, answers that hit the token budget, "No information
    available" answers, reflections stored;
  - a per-question table: gold answer and each strategy's extracted answer (✓/✗);
  - MEM1's final <IS> state.
Writes outputs/checks/agent_run_outputs__<timestamp>.md.
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from evaluator.adamem_metrics import _answer_text  # noqa: E402
from evaluator.locomo_metrics import extract_answer  # noqa: E402

STRATEGIES = ("mem1", "rag", "episodic")
ABSTAIN = "no information available"


def load(path: Path, default=None):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return default


def short(text, n=90) -> str:
    text = " ".join(str(text if text is not None else "").split())
    return (text if len(text) <= n else text[: n - 1] + "…").replace("|", "\\|")


def pct(a: int, b: int) -> str:
    return f"{a}/{b}" + (f" ({a / b:.0%})" if b else "")


def strategy_summary(strategy: str, run: Path, budget: int | None) -> tuple[list[str], dict]:
    conv = load(run / "conversation.json", [])
    metrics = load(run / "metrics.json", {})
    status = load(run / "status.json", {})
    evals = {e["turn_id"]: e for e in load(run / "evaluation.json", {}).get("turn_evals", [])}
    ingest = [c for c in conv if c["role"] == "ingest"]
    queries = [c for c in conv if c["role"] == "query"]
    ss = lambda c: c.get("strategy_specific") or {}  # noqa: E731
    lines = [f"- status **{status.get('status')}**{(' — ' + short(status.get('error'), 200)) if status.get('error') else ''}; "
             f"success {metrics.get('task_success_rate', 0):.2f}, accuracy {metrics.get('answer_accuracy', 0):.2f} "
             f"over {metrics.get('num_scored_turns')} questions; avg turn {metrics.get('avg_turn_ms', 0) / 1000:.1f} s"]
    if strategy == "mem1":
        ing = [ss(c) for c in ingest]
        sizes = [s.get("state_token_count") or 0 for s in ing]
        lines += [
            f"- ingest: format_ok {pct(sum(bool(s.get('format_ok')) for s in ing), len(ing))}, "
            f"state updated {pct(sum(bool(s.get('state_updated')) for s in ing), len(ing))}, "
            f"wrote <output> after </IS> {sum(bool(s.get('has_output')) for s in ing)}, "
            f"tool call after </IS> {sum(bool(s.get('stray_tool_call_ingest')) for s in ing)}, "
            f"prompt over 2,048 tokens {sum(bool(s.get('over_trained_length')) for s in ing)}",
            f"- <IS> size in tokens after each ingest: {sizes}",
        ]
        q = [ss(c) for c in queries]
        lines.append(f"- queries: format_ok {pct(sum(bool(s.get('format_ok')) for s in q), len(q))}, "
                     f"has <output> {sum(bool(s.get('has_output')) for s in q)}, "
                     f"tool call at query {sum(bool(s.get('tool_call_at_query')) for s in q)}, "
                     f"max completion tokens {max([s.get('completion_tokens') or 0 for s in q] or [0])}")
    else:
        q = [ss(c) for c in queries]
        comp = [s.get("completion_tokens") or 0 for s in q]
        answers = [(s.get("parsed_output") or "").strip().lower() for s in q]
        lines.append(f"- answers: closed </output> {pct(sum(bool(s.get('closed_tag')) for s in q), len(q))}, "
                     f"hit the {budget}-token budget {sum(c >= (budget or 10**9) for c in comp)}, "
                     f"'No information available' {sum(a.startswith(ABSTAIN) for a in answers)}, "
                     f"completion tokens median {statistics.median(comp) if comp else 0} max {max(comp or [0])}")
        if strategy == "episodic":
            refl = [ss(c) for c in ingest if ss(c).get("is_reflection_call")]
            lines.append(f"- reflections stored {pct(sum(bool(s.get('reflection_stored')) for s in refl), len(refl))}")
    answers = {}
    for c in queries:
        e = evals.get(c["turn_id"], {})
        details = e.get("details") or {}
        extracted = details.get("extracted_answer")
        if extracted is None:
            extracted = (_answer_text if c.get("turn_metadata", {}).get("metric") == "adamem_hybrid"
                         else extract_answer)(c.get("response") or "")
        answers[c["turn_id"]] = {"q": c["observation"], "gold": c.get("expected_answer"),
                                 "answer": extracted, "ok": e.get("task_success")}
    final_is = ingest[-1]["strategy_specific"].get("is_state_after") if strategy == "mem1" and ingest else None
    return lines, {"answers": answers, "final_is": final_is}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folders", nargs="+", type=Path)
    ap.add_argument("--out-dir", type=Path, default=ROOT / "outputs" / "checks")
    args = ap.parse_args()
    lines = ["# Agent run outputs", ""]
    for folder in args.folders:
        folder = folder if folder.is_absolute() else ROOT / folder
        info = load(folder / "run_info.json", {})
        lines += [f"## `{folder.name}`", ""]
        for strategy, run in (info.get("runs") or {}).items():
            m = run.get("model", {})
            lines.append(f"- run_info {strategy}: {run.get('status')}, {m.get('agent_model')} "
                         f"({m.get('hf_name')}, adapter {str(m.get('adapter_sha256') or '-')[:12]}, "
                         f"{m.get('prompt_format')}, {m.get('generation_backend')}), max_new_tokens {m.get('max_new_tokens')}")
        cfg_budget = None
        for raw_bench in sorted((folder / "raw").glob("*")):
            for session in sorted(p for p in raw_bench.iterdir() if p.is_dir()):
                lines += ["", f"### session `{session.name}`", ""]
                per = {}
                for strategy in STRATEGIES:
                    seeds = sorted((session / strategy).glob("seed*"))
                    if not seeds:
                        lines.append(f"**{strategy}**: no run")
                        continue
                    cfg = load(seeds[0] / "config.json", {})
                    cfg_budget = (cfg.get("model") or {}).get("max_new_tokens")
                    summary, per[strategy] = strategy_summary(strategy, seeds[0], cfg_budget)
                    lines += [f"**{strategy}** (`{seeds[0].relative_to(folder)}`)", *summary, ""]
                qids = list(next(iter(per.values()))["answers"]) if per else []
                if qids:
                    present = [s for s in STRATEGIES if s in per]
                    lines += ["| q | question | gold | " + " | ".join(present) + " |",
                              "|---|---|---|" + "---|" * len(present)]
                    for qid in qids:
                        first = next(per[s]["answers"][qid] for s in present if qid in per[s]["answers"])
                        cells = []
                        for s in present:
                            a = per[s]["answers"].get(qid)
                            cells.append("-" if a is None else f"{'✓' if a['ok'] else '✗'} {short(a['answer'], 70)}")
                        lines.append(f"| {qid} | {short(first['q'], 70)} | {short(first['gold'], 50)} | "
                                     + " | ".join(cells) + " |")
                if per.get("mem1", {}).get("final_is") is not None:
                    lines += ["", "MEM1 final `<IS>`:", "", "```text", per["mem1"]["final_is"][:2500], "```"]
        lines.append("")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    report = args.out_dir / f"agent_run_outputs__{time.strftime('%Y%m%d-%H%M%S')}.md"
    report.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
