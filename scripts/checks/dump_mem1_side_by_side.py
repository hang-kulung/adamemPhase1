#!/usr/bin/env python
"""Side-by-side MEM1 transcripts from two run groups, for reading by hand.

    python scripts/checks/dump_mem1_side_by_side.py \
        --a tool_result outputs/locomo__agents__S ... --b user_observation outputs/locomo__agents_obs__S ... \
        [--sessions locomo_conv-26_s18 S001__T01 ...] [--chars 700]

For every chosen session present in both groups, writes each turn in order: the observation (or
question and gold answer), then for each group the step diagnostics (finish reason, cache hit,
state updated), the <IS> after the step (ingest) or the answer (query). <IS> text is cut to
--chars characters; a runaway's raw response tail is shown instead so the loop is visible.
Writes outputs/checks/mem1_side_by_side__<timestamp>.md.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def runs(folders: list[str]) -> dict[str, Path]:
    out = {}
    for f in folders:
        for run in Path(f).glob("raw/*/*/mem1/seed*"):
            if (run / "conversation.json").exists():
                out[run.parents[1].name] = run
    return out


def cut(text: str, n: int) -> str:
    text = (text or "").strip()
    return text if len(text) <= n else text[:n] + f" …[+{len(text) - n} chars]"


def steps(run: Path) -> list[dict]:
    order = [t["turn_id"] for t in json.loads((run / "conversation.json").read_text())]
    return [json.loads((run / "checkpoints" / t / "turn.json").read_text()) for t in order
            if (run / "checkpoints" / t / "turn.json").exists()]


def side(rec: dict, n: int) -> str:
    c = rec["conversation"]
    ss = c.get("strategy_specific") or {}
    tags = f"finish={ss.get('finish_reason')} cache={ss.get('cache_hit')} " \
           f"updated={ss.get('state_updated')} tokens={ss.get('completion_tokens')}"
    if c["role"] == "ingest":
        if ss.get("finish_reason") == "length":
            body = "RUNAWAY, previous state kept. Response tail:\n" + (c.get("response") or "")[-400:]
        else:
            body = cut((rec.get("state_snapshot") or {}).get("is_state", ""), n)
    else:
        ev = (rec.get("evaluation") or {}).get("details") or {}
        body = "ANSWER: " + cut(ev.get("extracted_answer") or c.get("response") or "", n)
    return f"_{tags}_\n\n```text\n{body}\n```"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--a", nargs="+", required=True, metavar=("NAME", "FOLDER"))
    ap.add_argument("--b", nargs="+", required=True, metavar=("NAME", "FOLDER"))
    ap.add_argument("--sessions", nargs="*", default=None)
    ap.add_argument("--chars", type=int, default=700)
    ap.add_argument("--out", type=Path, default=ROOT / "outputs" / "checks")
    args = ap.parse_args()
    (na, *fa), (nb, *fb) = args.a, args.b
    ra, rb = runs(fa), runs(fb)
    chosen = args.sessions or sorted(set(ra) & set(rb))
    lines = [f"# MEM1 side by side: {na} vs {nb}", "", f"Generated {time.strftime('%Y-%m-%d %H:%M:%S')}.", ""]
    for s in chosen:
        if s not in ra or s not in rb:
            lines += [f"## {s}: missing in one group", ""]
            continue
        sa, sb = steps(ra[s]), steps(rb[s])
        lines += [f"## {s}", ""]
        for x, y in zip(sa, sb):
            c = x["conversation"]
            head = c.get("observation") or ""
            gold = f"\n\nGOLD: {c.get('expected_answer')}" if c["role"] != "ingest" else ""
            lines += [f"### {c['turn_id']} ({c['role']})", "", "```text", cut(head, 600) + gold, "```", "",
                      f"**{na}** " + side(x, args.chars), "", f"**{nb}** " + side(y, args.chars), ""]
    args.out.mkdir(parents=True, exist_ok=True)
    out = args.out / f"mem1_side_by_side__{time.strftime('%Y%m%d-%H%M%S')}.md"
    out.write_text("\n".join(lines) + "\n")
    print(out)


if __name__ == "__main__":
    main()
