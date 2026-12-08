#!/usr/bin/env python
"""Prompt lengths of every recorded generation call in agent run folders.

    python scripts/checks/check_prompt_lengths.py outputs/<bench>__agents_full__<stamp> [more folders]

For each folder and strategy: number of generation calls with a recorded prompt_tokens (queries,
and Episodic reflection calls), median / p95 / max prompt length, the longest prompt that
succeeded, and the strategy runs that FAILED with their error type. Used to pick the prompt
length above which the T4 server switches attention kernel (see llm/qwen_wrapper.py), so that
every prompt that already succeeded stays on the kernel it ran with.
Writes outputs/checks/prompt_lengths__<timestamp>.md.
"""
from __future__ import annotations

import argparse
import collections
import json
import re
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def load(path: Path, default=None):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return default


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folders", nargs="+", type=Path)
    ap.add_argument("--out-dir", type=Path, default=ROOT / "outputs" / "checks")
    args = ap.parse_args()
    lines = ["# Prompt lengths of recorded generation calls", ""]
    overall_max = (0, None)
    for folder in args.folders:
        folder = folder if folder.is_absolute() else ROOT / folder
        lines += [f"## `{folder.name}`", "",
                  "| strategy | runs (evaluated / failed / other) | calls | median | p95 | max ok | longest-prompt run |",
                  "|---|---|---|---|---|---|---|"]
        failures = []
        for strategy in ("rag", "episodic", "mem1"):
            runs = sorted(folder.glob(f"raw/*/*/{strategy}/seed*"))
            if not runs:
                continue
            counts = collections.Counter()
            lengths, longest = [], (0, None)
            for run in runs:
                status = (load(run / "status.json", {}) or {}).get("status")
                counts[status] += 1
                if status == "FAILED":
                    err = str((load(run / "status.json", {}) or {}).get("error"))
                    kind = re.search(r"\b(\w+(?:Error|Exception))\b", err)
                    failures.append((strategy, run.parts[-3], kind.group(1) if kind else err[:80]))
                for c in load(run / "conversation.json", []) or []:
                    tok = (c.get("strategy_specific") or {}).get("prompt_tokens")
                    if tok:
                        lengths.append(tok)
                        if tok > longest[0]:
                            longest = (tok, f"{run.parts[-3]}/{c['turn_id']}")
            if longest[0] > overall_max[0]:
                overall_max = (longest[0], f"{folder.name}:{strategy}:{longest[1]}")
            q = sorted(lengths)
            p95 = q[int(0.95 * (len(q) - 1))] if q else 0
            lines.append(f"| {strategy} | {counts['EVALUATED']} / {counts['FAILED']} / "
                         f"{sum(v for k, v in counts.items() if k not in ('EVALUATED', 'FAILED'))} | {len(q)} | "
                         f"{statistics.median(q) if q else 0:.0f} | {p95} | {longest[0]} | `{longest[1]}` |")
        if failures:
            by_err = collections.Counter(e for _, _, e in failures)
            lines += ["", "Failed runs: " + "; ".join(f"{n}× {e}" for e, n in by_err.items()),
                      "", "Examples: " + ", ".join(f"{s}/{sid}" for s, sid, _ in failures[:6])]
        lines.append("")
    lines += [f"**Longest prompt that succeeded anywhere: {overall_max[0]} tokens** (`{overall_max[1]}`)", ""]
    args.out_dir.mkdir(parents=True, exist_ok=True)
    report = args.out_dir / f"prompt_lengths__{time.strftime('%Y%m%d-%H%M%S')}.md"
    report.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(report)


if __name__ == "__main__":
    sys.exit(main())
