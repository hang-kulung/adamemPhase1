"""Stage 3 report for the adaptive dev run (no LLM inference).

Reads every memory_dump/routing.json under a run root and writes
outputs/checks/adaptive_stage3_report__<YYYYMMDD-HHMMSS>.md with:
- share of dev queries whose Read features f16-f18 changed because of fix 1
  (state at the turn before the evaluation turn vs. the state after the last ingest turn),
  per configuration and overall;
- median and largest total prompt tokens per configuration (Qwen tokenizer counts).

Usage: python scripts/checks/report_adaptive_stage3.py <run_root>
"""
import argparse
import json
import statistics
import sys
from datetime import datetime
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = REPO_ROOT / "outputs" / "checks"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("run_root", type=Path)
    args = ap.parse_args(argv)
    root = args.run_root if args.run_root.is_absolute() else REPO_ROOT / args.run_root

    files = sorted(root.rglob("memory_dump/routing.json"))
    if not files:
        print(f"no routing.json under {root}", file=sys.stderr)
        return 1

    per_cfg = {}          # cfg -> {"n": int, "changed": int, "missing_fix1": int, "tokens": [..]}
    total_n = total_changed = total_missing = 0
    for f in files:
        data = json.loads(f.read_text(encoding="utf-8"))
        cfg = data.get("configuration", "unknown")
        s = per_cfg.setdefault(cfg, {"n": 0, "changed": 0, "missing_fix1": 0, "tokens": [], "none_tokens": 0})
        for q in data.get("query", []):
            s["n"] += 1
            total_n += 1
            f1 = q.get("fix1_counterfactual")
            if not isinstance(f1, dict) or not isinstance(f1.get("f16_18_changed"), bool):
                s["missing_fix1"] += 1
                total_missing += 1
            elif f1["f16_18_changed"]:
                s["changed"] += 1
                total_changed += 1
            tok = q.get("total_prompt_tokens")
            if isinstance(tok, int):
                s["tokens"].append(tok)
            else:
                s["none_tokens"] += 1

    try:
        shown_root = root.relative_to(REPO_ROOT)
    except ValueError:
        shown_root = root

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    out = OUT_DIR / f"adaptive_stage3_report__{stamp}.md"

    share_all = (total_changed / total_n) if total_n else 0.0
    lines = [
        f"# Adaptive Stage 3 report: {shown_root}",
        "",
        f"Generated: {datetime.now().isoformat(timespec='seconds')}",
        "",
        "## Disclosures",
        "",
        "- LLM: none. The run uses the mock LLM backend; prompt tokens are built before generation, so they do not depend on LLM output.",
        "- Embeddings: real BGE (`BAAI/bge-small-en-v1.5`, CPU).",
        "- Token counts: Qwen2.5-7B tokenizer only (no model weights). Counts are routing `total_prompt_tokens`.",
        "- Data: dev sessions only. Held-out rows were not used.",
        "- Stage 3 scope: no Stage 3 definition exists in the repository. Scope was taken from the instruction 'dev sessions, BGE only, no LLM'.",
        "- Fix 1 was already correct in code (features use the turn before the evaluation turn, as in training). The share below measures the counterfactual: features recomputed with the state after the last ingest turn. It is not a bug count.",
        "- Question contamination: the evaluation question is also ingested as a turn and can return as a top RAG memory. This is not corrected here.",
        "",
        "## Fix 1: share of dev queries whose Read features f16-f18 changed",
        "",
        "| configuration | queries | changed | share changed | missing fix1 record |",
        "|---|---|---|---|---|",
    ]
    for cfg in sorted(per_cfg):
        s = per_cfg[cfg]
        share = (s["changed"] / s["n"]) if s["n"] else 0.0
        lines.append(f"| {cfg} | {s['n']} | {s['changed']} | {share:.4f} | {s['missing_fix1']} |")
    lines.append(f"| **all** | {total_n} | {total_changed} | {share_all:.4f} | {total_missing} |")

    lines += [
        "",
        "## Total prompt tokens per configuration (Qwen tokenizer counts)",
        "",
        "| configuration | queries with count | median | largest | missing count |",
        "|---|---|---|---|---|",
    ]
    for cfg in sorted(per_cfg):
        toks = per_cfg[cfg]["tokens"]
        if toks:
            med = statistics.median(toks)
            mx = max(toks)
            lines.append(f"| {cfg} | {len(toks)} | {med:g} | {mx} | {per_cfg[cfg]['none_tokens']} |")
        else:
            lines.append(f"| {cfg} | 0 | n/a | n/a | {per_cfg[cfg]['none_tokens']} |")

    lines += ["", f"Run files read: {len(files)}", ""]
    out.write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote {out.relative_to(REPO_ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
