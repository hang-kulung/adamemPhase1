#!/usr/bin/env python
"""Run the SFT validation steps through the served MEM1 model and score them.

Purpose: check that the fine-tuned adapter, served 4-bit on Colab through our renderer, behaves
like it did in the fp16 training evaluation (SFT run 3 best on val.jsonl: protocol 100%,
decision accuracy 91.8%, valid calls 97.2%, args exact 65.1%).

Inputs are rendered exactly like training (the same reconstruction as
check_mem1_render_vs_sft.py, which proved our renderer is byte-identical). Needs the MEM1 model
loaded on the Colab server (it never switches models).

    python scripts/checks/check_adapter_parity.py [--limit N]

Writes outputs/checks/adapter_parity__<timestamp>.md and .jsonl (one line per step).
Metrics (close to the SFT eval_mem1 definitions):
  protocol      reply passes the strict contract validator
  decision      reply kind (tool_call / output) equals the reference kind
  call_valid    predicted calls: JSON ok, tool listed in <tools>, required args present
  name_match    reference-call steps: predicted tool name == reference name
  args_exact    reference-call steps: predicted arguments == reference arguments
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from check_mem1_render_vs_sft import ROW_RE, load_mem1_data  # noqa: E402

from agents.mem1.contract import Mem1Contract  # noqa: E402
from llm.agent_models import load_agent_models, spec_for_agent  # noqa: E402
from llm.model_spec import describe  # noqa: E402
from llm.remote_backend import RemoteQwenBackend  # noqa: E402

FP16_REFERENCE = {"protocol": 1.0, "decision": 0.918, "call_valid": 0.972, "args_exact": 0.651}


def _kind(validation: dict) -> str | None:
    if validation["has_tool_call"] and not validation["has_output"]:
        return "tool_call"
    if validation["has_output"] and not validation["has_tool_call"]:
        return "output"
    return None


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sft-root", type=Path, default=ROOT.parent / "SFT_training_results")
    ap.add_argument("--data", default="input/val.jsonl")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--max-new-tokens", type=int, default=512)
    ap.add_argument("--out-dir", type=Path, default=ROOT / "outputs" / "checks")
    args = ap.parse_args()

    mem1_data = load_mem1_data(args.sft_root / "sft-checkpoint1.ipynb")
    contract = Mem1Contract.load(ROOT / "configs" / "mem1_contract.yaml")
    config = load_agent_models()
    spec = spec_for_agent(config, "mem1")
    llm = RemoteQwenBackend(spec, switch=False)
    rows = mem1_data["load_jsonl"](args.sft_root / args.data)
    by_turn = {(r["trajectory_id"], int(r["turn_index"])): r for r in rows}
    rows = rows[: args.limit] if args.limit else rows

    stamp = time.strftime("%Y%m%d-%H%M%S")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = args.out_dir / f"adapter_parity__{stamp}.jsonl"
    counts = {"steps": 0, "protocol": 0, "decision": 0, "pred_calls": 0, "call_valid": 0,
              "ref_calls": 0, "name_match": 0, "args_exact": 0, "over_2048": 0}
    seconds = 0.0
    with jsonl_path.open("w", encoding="utf-8") as out:
        for row in rows:
            m = ROW_RE.fullmatch(row["input"])
            values = {"user": m["user"], "tools": json.loads(m["tools"]),
                      "context": json.loads(m["context"]), "previous_state": m["IS"]}
            previous_call = None
            if m["result"] is not None:
                values["tool_results"] = [json.loads(m["result"])]
                prev = by_turn.get((row["trajectory_id"], int(row["turn_index"]) - 1))
                calls = mem1_data["TOOL_CALL_BLOCK_RE"].findall(prev["target"]) if prev else []
                previous_call = calls[0] if calls else None
            prompt = contract.render(values, mode="query", previous_tool_call=previous_call)
            result = llm.generate(prompt, args.max_new_tokens, 0.0)
            seconds += result.generation_latency_ms / 1000
            pred, ref = contract.validate(result.response), contract.validate(row["target"])
            pred_kind, ref_kind = _kind(pred), _kind(ref)
            tools = {t["name"]: t for t in values["tools"].get("tools", [])}
            rec = {"example_id": row["example_id"], "ref_kind": ref_kind, "pred_kind": pred_kind,
                   "protocol": pred["format_ok"], "prompt_tokens": result.prompt_tokens,
                   "response": result.response}
            counts["steps"] += 1
            counts["protocol"] += pred["format_ok"]
            counts["decision"] += pred_kind == ref_kind
            counts["over_2048"] += (result.prompt_tokens or 0) + (result.completion_tokens or 0) > 2048
            call = pred.get("parsed_tool_call_json") if pred_kind == "tool_call" else None
            if pred_kind == "tool_call":
                counts["pred_calls"] += 1
                required = ((tools.get(call["name"], {}).get("inputSchema") or {}).get("required", [])
                            if isinstance(call, dict) and isinstance(call.get("name"), str) else None)
                valid = (pred["tool_call_json_ok"] and isinstance(call, dict) and call["name"] in tools
                         and all(k in call.get("arguments", {}) for k in required or []))
                counts["call_valid"] += bool(valid)
                rec["call_valid"] = bool(valid)
            if ref_kind == "tool_call":
                counts["ref_calls"] += 1
                ref_call = ref["parsed_tool_call_json"]
                name_ok = isinstance(call, dict) and call.get("name") == ref_call["name"]
                args_ok = name_ok and call.get("arguments") == ref_call["arguments"]
                counts["name_match"] += name_ok
                counts["args_exact"] += args_ok
                rec.update({"name_match": name_ok, "args_exact": args_ok})
            out.write(json.dumps(rec, ensure_ascii=False) + "\n")
            if counts["steps"] % 10 == 0:
                print(f"[parity] {counts['steps']}/{len(rows)} steps, "
                      f"protocol {counts['protocol']}/{counts['steps']}", flush=True)

    def rate(num: str, den: str) -> str:
        return f"{counts[num] / counts[den]:.1%} ({counts[num]}/{counts[den]})" if counts[den] else "n/a"

    lines = [f"# Adapter parity: served MEM1 model on `{args.data}`", "",
             f"- model: {describe(spec)}",
             f"- steps: {counts['steps']}{' (limited)' if args.limit else ''}; "
             f"model time {seconds / 60:.1f} min ({seconds / max(counts['steps'], 1):.1f} s/step)",
             f"- per-step records: `{jsonl_path.relative_to(ROOT)}`", "",
             "| metric | served 4-bit | fp16 training eval (run 3 best) |", "|---|---|---|",
             f"| protocol (strict format) | {rate('protocol', 'steps')} | {FP16_REFERENCE['protocol']:.1%} |",
             f"| decision accuracy | {rate('decision', 'steps')} | {FP16_REFERENCE['decision']:.1%} |",
             f"| valid calls (of predicted calls) | {rate('call_valid', 'pred_calls')} | {FP16_REFERENCE['call_valid']:.1%} |",
             f"| tool name match (of reference calls) | {rate('name_match', 'ref_calls')} | - |",
             f"| args exact (of reference calls) | {rate('args_exact', 'ref_calls')} | {FP16_REFERENCE['args_exact']:.1%} |",
             f"| prompt + reply > 2048 tokens | {counts['over_2048']} | - |", "",
             "The fp16 numbers come from the SFT notebook's eval_mem1, whose exact metric definitions may differ "
             "slightly from this script's (see the docstring)."]
    report = args.out_dir / f"adapter_parity__{stamp}.md"
    report.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
