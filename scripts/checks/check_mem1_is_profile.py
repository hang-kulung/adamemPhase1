#!/usr/bin/env python
"""What MEM1's <IS> holds: SFT training targets versus real benchmark runs.

    python scripts/checks/check_mem1_is_profile.py \
        --sft ../SFT_training_results/input/merged_dataset.jsonl [--sft other.jsonl ...] \
        --runs outputs/locomo__agents__<stamp> outputs/mab__agents__<stamp> ...

SFT rows (per metadata.source):
  * trajectory length (rows per trajectory_id), input and target-<IS> size in words;
  * share of target <IS> with a "Next:" plan line / a "Task:" line;
  * carry-over: share of fact tokens (numbers, capitalised names) in the input's <tool_result>
    and <context> that the target <IS> keeps;
  * answer source, for final rows: share of the <output>'s fact tokens found in the input <IS>
    versus in the same input's <tool_result>/<context>/<user>, i.e. whether the training ever
    asked the model to answer from facts it stored earlier.
MEM1 runs (strategy mem1 in each folder):
  * <IS> size on ingest, share unchanged, share with "Next:";
  * immediate capture: share of the observation's fact tokens kept in the <IS> written for it;
  * answer-in-<IS>: for each scored query, share of the expected answer's fact tokens present in
    the <IS> the model was given, against the same share over all ingest observations (ceiling).
Fact tokens are a lexical proxy (no model); read the shares as rough, comparative evidence.
Writes outputs/checks/mem1_is_profile__<timestamp>.md.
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
SECTION = re.compile(r"<(user|tools|context|IS|tool_call|tool_result)>\n(.*?)\n</\1>", re.S)
TARGET_IS = re.compile(r"<IS>(.*?)</IS>", re.S)
OUTPUT = re.compile(r"<output>(.*?)(?:</output>|$)", re.S)
STOP = set("""the this that there these those what when where which who why how and but for with from into
your you our their they she his her its are was were will would can could should have has had not
yes okay hey thanks thank also just then than about after before today yesterday tomorrow next task
user tool tools none true false null text type content iserror structuredcontent""".split())
TOKEN = re.compile(r"\d[\d.,:/-]*\d|\d|[A-Za-z][A-Za-z'-]{2,}")


def facts(text: str) -> set[str]:
    out = set()
    for m in TOKEN.finditer(text or ""):
        tok = m.group(0)
        if tok[0].isdigit():
            out.add(tok.strip(".,:/-"))
        elif tok[0].isupper() and tok.lower() not in STOP:
            out.add(tok.lower())
    return out


def kept(src: set[str], dst: str) -> float | None:
    if not src:
        return None
    low = (dst or "").lower()
    return sum(1 for t in src if t in low) / len(src)


def words(text: str) -> int:
    return len((text or "").split())


def stats(xs: list[float], pct: bool = False) -> str:
    xs = [x for x in xs if x is not None]
    if not xs:
        return "–"
    q = sorted(xs)
    p95 = q[-(-95 * (len(q) - 1) // 100)]
    f = (lambda v: f"{100 * v:.0f}%") if pct else (lambda v: f"{v:.0f}")
    return f"{f(statistics.mean(q)) if pct else f(statistics.median(q))} (p95 {f(p95)}, n={len(q)})" if not pct \
        else f"{f(statistics.mean(q))} (n={len(q)})"


def share(flags: list[bool]) -> str:
    return f"{100 * sum(flags) / len(flags):.0f}% ({sum(flags)}/{len(flags)})" if flags else "–"


def profile_sft(paths: list[Path]) -> list[str]:
    by_src: dict[str, list[dict]] = collections.defaultdict(list)
    for p in paths:
        for line in p.open(encoding="utf-8"):
            r = json.loads(line)
            src = (r.get("metadata") or {}).get("source") or p.stem
            by_src[src].append(r)
    lines = ["## SFT training targets", "",
             "| source | rows (action / final) | rows per trajectory | input words | target IS words | IS has `Next:` | IS has `Task:` | tool_result/context facts kept in IS | final answer facts found in input IS | … in same turn's tool_result/context/user |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for src, rows in sorted(by_src.items()):
        per_traj = collections.Counter(r["trajectory_id"] for r in rows)
        is_words, nxt, task, carry, ans_is, ans_turn = [], [], [], [], [], []
        for r in rows:
            sec = dict((k, v) for k, v in SECTION.findall(r["input"]))
            m = TARGET_IS.search(r["target"])
            tis = m.group(1) if m else ""
            is_words.append(words(tis))
            nxt.append("next:" in tis.lower())
            task.append("task:" in tis.lower())
            obs = sec.get("tool_result", "") + "\n" + sec.get("context", "")
            if r["target_type"] == "action" and sec.get("tool_result"):
                carry.append(kept(facts(sec["tool_result"]), tis))
            if r["target_type"] == "final":
                out = OUTPUT.search(r["target"])
                af = facts(out.group(1) if out else "")
                ans_is.append(kept(af, sec.get("IS", "")))
                ans_turn.append(kept(af, obs + "\n" + sec.get("user", "")))
        kinds = collections.Counter(r["target_type"] for r in rows)
        lines.append(f"| {src} | {len(rows)} ({kinds['action']} / {kinds['final']}) | "
                     f"{stats(list(per_traj.values()))}, max {max(per_traj.values())} | "
                     f"{stats([words(r['input']) for r in rows])} | {stats(is_words)} | {share(nxt)} | {share(task)} | "
                     f"{stats(carry, True)} | {stats(ans_is, True)} | {stats(ans_turn, True)} |")
    lines += ["", "Word counts are whitespace words (about 1.3–1.5 Qwen tokens each). Fact shares are means "
              "over rows that have any fact token.", ""]
    return lines


def load(path: Path, default=None):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return default


def profile_runs(folders: list[Path]) -> list[str]:
    lines = ["## MEM1 benchmark runs", "",
             "| folder | sessions | ingest steps | IS words (median, p95) | IS unchanged | IS has `Next:` | observation facts captured | queries | expected-answer facts in IS given | … anywhere in ingested observations | examples (answer facts never in IS) |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for folder in folders:
        folder = folder if folder.is_absolute() else ROOT / folder
        runs = sorted(folder.glob("raw/*/*/mem1/seed*"))
        if not runs:
            continue
        is_words, unchanged, nxt, capture, in_is, in_obs, examples = [], [], [], [], [], [], []
        for run in runs:
            conv = load(run / "conversation.json", []) or []
            state, seen = "", []
            for c in conv:
                ss = c.get("strategy_specific") or {}
                if c.get("role") == "ingest":
                    new = ss.get("parsed_is")
                    if new is None:
                        continue
                    is_words.append(words(new))
                    unchanged.append(new.strip() == state.strip())
                    nxt.append("next:" in new.lower())
                    capture.append(kept(facts(c.get("observation", "")), new))
                    seen.append(c.get("observation", ""))
                    state = new
                elif c.get("role") == "query" and c.get("expected_answer") not in (None, "", "None"):
                    af = facts(str(c["expected_answer"]))
                    if not af:
                        continue
                    a, b = kept(af, state), kept(af, "\n".join(seen))
                    in_is.append(a)
                    in_obs.append(b)
                    if a == 0 and b and b >= 0.5 and len(examples) < 3:
                        examples.append(f"{run.parts[-3]}/{c['turn_id']}")
        lines.append(f"| `{folder.name}` | {len(runs)} | {len(is_words)} | {stats(is_words)} | {share(unchanged)} | "
                     f"{share(nxt)} | {stats(capture, True)} | {len(in_is)} | {stats(in_is, True)} | "
                     f"{stats(in_obs, True)} | {', '.join(examples) or '–'} |")
    lines += ["", "\"IS given\" is the last <IS> written before the query, which is the one the query sees. "
              "AdaMem tasks replay their session per task, so its counts are per task run.", ""]
    return lines


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sft", nargs="*", type=Path, default=[])
    ap.add_argument("--runs", nargs="*", type=Path, default=[])
    ap.add_argument("--out-dir", type=Path, default=ROOT / "outputs" / "checks")
    args = ap.parse_args()
    lines = ["# MEM1 <IS> profile: training targets vs benchmark runs", "",
             "Inputs: " + ", ".join(f"`{p}`" for p in [*args.sft, *args.runs]), ""]
    if args.sft:
        lines += profile_sft(args.sft)
    if args.runs:
        lines += profile_runs(args.runs)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    report = args.out_dir / f"mem1_is_profile__{time.strftime('%Y%m%d-%H%M%S')}.md"
    report.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(report)


if __name__ == "__main__":
    sys.exit(main())
