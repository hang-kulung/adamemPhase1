#!/usr/bin/env python
"""Check that the MEM1 contract renderer reproduces the SFT training inputs byte-for-byte.

Reference: the training notebook's own `mem1_data.py` (executed from the notebook cell, not
re-implemented), i.e. build_model_input(derive_prompts_with_previous_tool_calls(rows)).
Candidate: agents.mem1.contract.Mem1Contract.render() fed with the parts of each row
(user, tools, context, IS, tool_result) and the previous turn's <tool_call> block.

    python scripts/checks/check_mem1_render_vs_sft.py --sft-root ../SFT_training_results

Writes outputs/checks/mem1_render_vs_sft__<timestamp>.md
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from agents.mem1.contract import Mem1Contract  # noqa: E402

ROW_RE = re.compile(
    r"<user>\n(?P<user>.*?)\n</user>\n\n<tools>\n(?P<tools>.*?)\n</tools>\n\n"
    r"<context>\n(?P<context>.*?)\n</context>\n\n<IS>\n(?P<IS>.*?)\n</IS>"
    r"(?:\n\n<tool_result>\n(?P<result>.*?)\n</tool_result>)?", re.DOTALL)


def load_mem1_data(notebook: Path) -> dict:
    """Execute the notebook's `%%writefile mem1_data.py` cell and return its namespace."""
    nb = json.loads(notebook.read_text(encoding="utf-8"))
    for cell in nb["cells"]:
        source = "".join(cell.get("source", []))
        if source.startswith("%%writefile") and "mem1_data" in source.splitlines()[0]:
            namespace: dict = {"__name__": "mem1_data"}
            exec(compile(source.split("\n", 1)[1], "mem1_data.py", "exec"), namespace)
            return namespace
    raise SystemExit(f"no mem1_data.py cell in {notebook}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sft-root", type=Path, default=ROOT.parent / "SFT_training_results")
    ap.add_argument("--notebook", default="sft-checkpoint1.ipynb")
    ap.add_argument("--data", nargs="+", default=["input/train.jsonl", "input/val.jsonl"])
    ap.add_argument("--contract", type=Path, default=ROOT / "configs" / "mem1_contract.yaml")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "outputs" / "checks")
    args = ap.parse_args()

    mem1_data = load_mem1_data(args.sft_root / args.notebook)
    contract = Mem1Contract.load(args.contract)
    system_ok = contract.system_prompt() == mem1_data["SYSTEM_PROMPT"].strip()
    report_rows = []
    for rel in args.data:
        rows = mem1_data["load_jsonl"](args.sft_root / rel)
        derived = mem1_data["derive_prompts_with_previous_tool_calls"](rows, verbose=False)
        by_turn = {(r["trajectory_id"], int(r["turn_index"])): r for r in rows}
        stats = {"rows": 0, "identical": 0, "unparsed": [], "mismatch": [], "continuations": 0}
        for row in derived:
            stats["rows"] += 1
            expected = mem1_data["build_model_input"](row["_model_input"])
            m = ROW_RE.fullmatch(row["input"])
            if not m:
                stats["unparsed"].append(row["example_id"])
                continue
            values = {"user": m["user"], "tools": json.loads(m["tools"]),
                      "context": json.loads(m["context"]), "previous_state": m["IS"]}
            previous_call = None
            if m["result"] is not None:
                stats["continuations"] += 1
                values["tool_results"] = [json.loads(m["result"])]
                prev = by_turn.get((row["trajectory_id"], int(row["turn_index"]) - 1))
                calls = mem1_data["TOOL_CALL_BLOCK_RE"].findall(prev["target"]) if prev else []
                previous_call = calls[0] if calls else None
            actual = contract.render(values, mode="query", previous_tool_call=previous_call)
            if actual == expected:
                stats["identical"] += 1
            else:
                pos = next((i for i, (a, b) in enumerate(zip(actual, expected)) if a != b),
                           min(len(actual), len(expected)))
                stats["mismatch"].append(f"{row['example_id']} (first difference at char {pos})")
        report_rows.append((rel, stats))

    stamp = time.strftime("%Y%m%d-%H%M%S")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    out = args.out_dir / f"mem1_render_vs_sft__{stamp}.md"
    total = sum(s["rows"] for _, s in report_rows)
    same = sum(s["identical"] for _, s in report_rows)
    lines = ["# MEM1 renderer vs SFT training inputs", "",
             f"Reference: `{args.notebook}` → mem1_data.build_model_input(derive_prompts_with_previous_tool_calls(rows))",
             f"Candidate: Mem1Contract.render() with `{args.contract.relative_to(ROOT)}`", "",
             f"- system prompt identical to SFT SYSTEM_PROMPT: **{'yes' if system_ok else 'NO'}**",
             f"- rows byte-identical: **{same}/{total}**", "",
             "| file | rows | with tool_result | identical | unparsed | mismatched | example failures |",
             "|---|---|---|---|---|---|---|"]
    for rel, s in report_rows:
        examples = ", ".join((s["unparsed"] + s["mismatch"])[:3]) or "-"
        lines.append(f"| {rel} | {s['rows']} | {s['continuations']} | {s['identical']} | "
                     f"{len(s['unparsed'])} | {len(s['mismatch'])} | {examples} |")
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(out)


if __name__ == "__main__":
    main()
