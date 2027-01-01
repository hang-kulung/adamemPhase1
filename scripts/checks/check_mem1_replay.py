"""Stage 1 MEM1 replay check. No LLM, no GPU.

Replays the saved MEM1 turns of the dev groups through the port's MEM1Agent
(agents/mem1/agent.py) using the saved MEM1 run artifacts (read-only, in adamem_MLP).
A replay LLM returns each saved reply and records the prompt the port renders. The check
compares, per turn:

  M1  rendered prompt is byte-identical to the saved prompt
  M2  token budget sent to the model equals the saved max_new_tokens
  M3  validation fields (format, <IS> count, closure, parsed values, flags) equal saved values
  M4  state chain: state before/after and state_updated equal saved values (ingest); query
      turns carry the same state (when saved)
  M5  query turns leave the state unchanged (no write-back)
  M6  no tool call in a query reply
  M7  retrieval content at query equals the replayed state (retrieval.json)
  M8  writes.json entry equals the replayed state after each ingest
  M9  memory_state.json equals the replayed state after each turn
  M0  folder group id matches source_session_id, and each folder replays without error

Scope: dev groups only (split == "dev" in the Read and Write datasets). Held-out folders
are skipped without being opened.

Not checked by replay: state token counts (no tokenizer in replay, so the port uses a word
count), latencies, and hidden states (none recorded).

Usage:
    HF_HUB_OFFLINE=1 python scripts/checks/check_mem1_replay.py
Writes outputs/checks/mem1_replay__<YYYYMMDD-HHMMSS>.md. Exit 0 on PASS.
"""
from __future__ import annotations

import csv
import datetime as dt
import json
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
sys.dont_write_bytecode = True

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from agents.mem1.agent import MEM1Agent, INTERFACE  # noqa: E402
from agents.mem1.contract import Mem1Contract  # noqa: E402
from llm.qwen_wrapper import GenerationResult  # noqa: E402
from schema.task_session import Turn  # noqa: E402

REF = Path("/home/hang_kulung21/Downloads/Major/adamem_MLP")
RUNS = REF / "full_benchmark_runs(1)"
DATASETS = REF / "datasets"
CONTRACT_PATH = ROOT / "configs" / "mem1_contract.yaml"
SEED_DIR = "seed1337"
BENCHES = ("adamem", "locomo")
EXAMPLES = 5

RULES = {
    "M0 group id": "Folder group id matches source_session_id; folder replays without error",
    "M1 prompt": "Rendered prompt (port contract) is byte-identical to the saved prompt",
    "M2 budget": "Token budget sent to the model equals the saved max_new_tokens",
    "M3 validation": "Validation fields equal saved values (format, <IS> count, closure, parsed, flags)",
    "M4 state chain": "State before/after and state_updated equal saved values",
    "M5 no write at query": "Query turns leave the state unchanged",
    "M6 query tool call": "No tool call in a query reply",
    "M7 retrieval": "Query retrieval content equals the replayed state (retrieval.json)",
    "M8 writes": "writes.json entry equals the replayed state after each ingest",
    "M9 memory_state": "memory_state.json equals the replayed state after each turn",
}

# Validation fields that decide behaviour. State fields are checked under M4.
CORE_KEYS = (
    "format_ok", "lenient_ok", "n_is", "state_closed", "has_tool_call", "has_output",
    "parsed_is", "parsed_outputs", "flags", "parsed_output", "parsed_tool_call",
    "tool_call_at_query", "stray_tool_call_ingest", "query_tool_call_is_format_failure",
    "hit_token_cap", "over_trained_length", "prompt_over_trained_length",
    "interface_mode", "ingest_framing",
)
STATE_KEYS = ("state_updated", "is_state_before", "is_state_after")
ABSENT = object()


class Tally:
    def __init__(self) -> None:
        self.checked: Counter = Counter()
        self.failed: Counter = Counter()
        self.examples: dict[str, list[str]] = defaultdict(list)

    def add(self, rule: str, ok: bool, where: str, note: str = "") -> None:
        self.checked[rule] += 1
        if not ok:
            self.failed[rule] += 1
            if len(self.examples[rule]) < EXAMPLES:
                self.examples[rule].append(f"{where}: {note}")


class ReplayLLM:
    """Stands in for the LLM. Returns the saved reply and records what the agent sent."""

    tokenizer = None  # no tokenizer, so the port falls back to a word count for state size

    def __init__(self) -> None:
        self.record: dict = {}
        self.sent_prompt = None
        self.sent_budget = None
        self.calls = 0

    def arm(self, record: dict) -> None:
        self.record = record
        self.sent_prompt = None
        self.sent_budget = None

    def generate(self, prompt, max_new_tokens, temperature, stop=None):
        self.calls += 1
        self.sent_prompt = prompt
        self.sent_budget = max_new_tokens
        ss = self.record.get("strategy_specific", {})
        return GenerationResult(
            response=self.record["response"],
            generation_latency_ms=0.0,
            prompt_tokens=ss.get("prompt_tokens"),
            completion_tokens=ss.get("completion_tokens"),
            attention_kernel=ss.get("attention_kernel"),
            finish_reason=ss.get("finish_reason"),
            cache_hit=bool(ss.get("cache_hit")),
        )


def load_json(path: Path):
    with path.open(encoding="utf-8") as fh:
        return json.load(fh)


def dev_groups() -> dict[str, set[str]]:
    per_dataset = {}
    for name, path in (("read", DATASETS / "read_mlp" / "read_mlp_dataset.csv"),
                       ("write", DATASETS / "write_mlp" / "write_mlp_dataset.csv")):
        groups: dict[str, set[str]] = defaultdict(set)
        with path.open(newline="", encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                if row["split"] == "dev":
                    groups[row["benchmark"]].add(row["group_id"])
        per_dataset[name] = {k: set(v) for k, v in groups.items()}
    if per_dataset["read"] != per_dataset["write"]:
        raise SystemExit("read and write dataset dev groups differ")
    return per_dataset["read"]


def folders_for(bench: str) -> list[Path]:
    root = RUNS / f"{bench}_agents_full" / "raw" / bench
    return sorted(p for p in root.iterdir() if p.is_dir())


def group_of(bench: str, name: str) -> str:
    return name.split("__")[0] if bench == "adamem" else name.split("_")[1]


def replay_folder(bench: str, folder: Path, group: str, contract: Mem1Contract,
                  llm: ReplayLLM, tally: Tally, stats: Counter, schema_missing: Counter) -> None:
    base = folder / "mem1" / SEED_DIR
    where_folder = f"{bench}/{folder.name}"
    conv = load_json(base / "conversation.json")
    cfg = load_json(base / "config.json")["mem1"]
    retrieval = {r.get("turn_id"): r for r in load_json(base / "retrieval.json")}
    writes = {w.get("turn_id"): w for w in load_json(base / "writes.json")}
    mstate = {m.get("turn_id"): m for m in load_json(base / "memory_state.json")}
    status = load_json(base / "status.json")
    stats[f"{bench} status {status.get('status')}"] += 1
    stats[f"{bench} sessions replayed"] += 1

    agent = MEM1Agent(llm, is_state_max_tokens=cfg["is_state_max_tokens"],
                      max_new_tokens=cfg["max_new_tokens"], temperature=0.0,
                      contract=contract, benchmark=bench, model_key=None,
                      query_max_new_tokens=cfg["query_max_new_tokens"],
                      ingest_framing=cfg["ingest_framing"])

    src = (conv[0].get("turn_metadata") or {}).get("source_session_id") if conv else None
    tally.add("M0 group id", src in (None, group), where_folder,
              f"source_session_id={src} folder group={group}")

    for rec in conv:
        turn_id = rec.get("turn_id")
        role = rec.get("role")
        where = f"{where_folder}/{turn_id}"
        stored = rec.get("strategy_specific", {})
        stats[f"{bench} turns {role}"] += 1
        for key in ("over_trained_length", "hit_token_cap", "cache_hit"):
            if stored.get(key) is True:
                stats[f"{bench} {role} {key}=True"] += 1
        if role == "ingest" and stored.get("state_updated") is False:
            stats[f"{bench} ingest state_updated=False"] += 1
        if role == "query" and stored.get("has_output") is False:
            stats[f"{bench} query no <output> block"] += 1
        stats[f"{bench} attention_kernel={stored.get('attention_kernel')}"] += 1

        turn = Turn(turn_id=turn_id, task_id=rec.get("task_id"), observation=rec.get("observation", ""),
                    metadata=dict(rec.get("turn_metadata") or {}), role=role)
        before = agent._is_state
        llm.arm(rec)

        if role == "ingest":
            writes_now, gen = agent.observe(turn)
            wr = writes_now[0]
            got = gen.strategy_specific
            saved_w = writes.get(turn_id)
            tally.add("M8 writes", saved_w is not None and saved_w.get("content") == wr.content
                      and saved_w.get("memory_id") == wr.memory_id
                      and saved_w.get("destination") == wr.destination, where,
                      "writes.json entry differs from replayed state")
            tally.add("M4 state chain",
                      stored.get("is_state_before") == before
                      and stored.get("is_state_after") == agent._is_state
                      and stored.get("state_updated") == got.get("state_updated"), where,
                      "state before/after/updated differs from saved")
        elif role == "query":
            ctx, _ = agent.retrieve(turn)
            saved_r = retrieval.get(turn_id) or {}
            items = saved_r.get("retrieved_items") or []
            saved_content = items[0].get("content") if items else None
            tally.add("M7 retrieval", saved_content == ctx and saved_r.get("query") == turn.observation,
                      where, "retrieval.json content differs from replayed state")
            gen = agent.generate(turn, ctx)
            got = gen.strategy_specific
            tally.add("M5 no write at query", agent._is_state == before, where,
                      "query turn changed the state")
            tally.add("M6 query tool call", not got.get("has_tool_call"), where,
                      "tool call in query reply (format failure)")
            if "is_state_before" in stored:
                tally.add("M4 state chain", stored.get("is_state_before") == before, where,
                          "query state before differs from saved")
        else:
            tally.add("M0 group id", False, where, f"unexpected role {role!r}")
            continue

        tally.add("M1 prompt", llm.sent_prompt == rec.get("prompt"), where,
                  "rendered prompt differs from saved prompt")
        tally.add("M2 budget", llm.sent_budget == stored.get("max_new_tokens"), where,
                  f"budget sent {llm.sent_budget}, saved {stored.get('max_new_tokens')}")
        bad = [k for k in CORE_KEYS if k in stored and got.get(k, ABSENT) != stored[k]]
        tally.add("M3 validation", not bad, where, f"fields differ: {bad}")

        for key in stored:
            if key not in got and key not in STATE_KEYS:
                schema_missing[key] += 1

        saved_m = mstate.get(turn_id)
        tally.add("M9 memory_state", saved_m is not None and saved_m.get("is_state") == agent._is_state,
                  where, "memory_state.json differs from replayed state")


def fmt_rate(n: int, d: int) -> str:
    return f"{n}/{d}" if d else "0/0"


def write_report(tally: Tally, stats: Counter, schema_missing: Counter, scope: dict,
                 overall_ok: bool, out_path: Path) -> None:
    lines = [
        "# MEM1 replay check (no LLM)",
        "",
        f"- Generated: {dt.datetime.now().isoformat(timespec='seconds')}",
        f"- Agent under test: `agents/mem1/agent.py` (`MEM1Agent`), interface `{INTERFACE}`",
        f"- Contract: `{CONTRACT_PATH.relative_to(ROOT)}`",
        f"- Saved artifacts (read-only): `{RUNS.relative_to(REF.parent)}`, seed `{SEED_DIR}`",
        f"- Scope: {scope['text']}",
        f"- Overall: **{'PASS' if overall_ok else 'FAIL'}**",
        "",
        "## Rules",
        "",
        "| Rule | Description | Checked | Failed | Result |",
        "|---|---|---|---|---|",
    ]
    for rule, desc in RULES.items():
        checked, failed = tally.checked[rule], tally.failed[rule]
        result = "PASS" if failed == 0 and checked > 0 else ("FAIL" if failed else "NOT RUN")
        lines.append(f"| {rule} | {desc} | {checked} | {failed} | {result} |")

    failing = [r for r in RULES if tally.failed[r]]
    if failing:
        lines += ["", "## Failure examples (first few per rule)", ""]
        for rule in failing:
            lines.append(f"### {rule}")
            lines += [f"- {ex}" for ex in tally.examples[rule]]
            lines.append("")

    lines += ["", "## Coverage", ""]
    for key in sorted(stats):
        lines.append(f"- {key}: {stats[key]}")

    lines += ["", "## Saved keys not produced by the port (names only)", ""]
    if schema_missing:
        for key, n in sorted(schema_missing.items()):
            lines.append(f"- `{key}`: {n} turns")
    else:
        lines.append("- none")

    lines += ["", "## Not checked by this replay", "",
              "- State token counts (`state_token_count`, `state_length_exceeded`): the replay has no tokenizer.",
              "- Latencies, hidden states (none recorded), and attention kernels (not recomputed).",
              "- Model behaviour: replies are the saved ones. This checks plumbing, format, and state rules only.",
              "- Held-out groups: not opened.", ""]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    contract = Mem1Contract.load(CONTRACT_PATH)
    dev = dev_groups()
    tally, stats, schema_missing = Tally(), Counter(), Counter()
    llm = ReplayLLM()
    missing_groups: dict[str, list[str]] = {}

    for bench in BENCHES:
        folders = folders_for(bench)
        seen_groups = set()
        skipped = 0
        for folder in folders:
            group = group_of(bench, folder.name)
            if group not in dev.get(bench, set()):
                skipped += 1
                continue
            seen_groups.add(group)
            try:
                replay_folder(bench, folder, group, contract, llm, tally, stats, schema_missing)
            except Exception as exc:  # recorded as a failure, the run continues
                tally.add("M0 group id", False, f"{bench}/{folder.name}", f"replay error: {exc!r}")
        stats[f"{bench} folders skipped (held-out or not dev)"] = skipped
        missing_groups[bench] = sorted(dev.get(bench, set()) - seen_groups)
        stats[f"{bench} dev groups with no folder"] = len(missing_groups[bench])
        print(f"{bench}: folders={len(folders)} dev_groups={len(dev.get(bench, set()))} "
              f"replayed_groups={len(seen_groups)} skipped={skipped}", flush=True)

    stats["LLM calls made by replay"] = llm.calls
    total_checked = sum(tally.checked.values())
    overall_ok = total_checked > 0 and all(tally.failed[r] == 0 and tally.checked[r] > 0 for r in RULES)

    scope = {"text": "dev groups only (adamem: "
             f"{len(dev.get('adamem', set()))} sessions; locomo: {len(dev.get('locomo', set()))} conversations)"}
    stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    out_path = ROOT / "outputs" / "checks" / f"mem1_replay__{stamp}.md"
    write_report(tally, stats, schema_missing, scope, overall_ok, out_path)

    print(f"checked: {total_checked} rule checks; LLM calls: {llm.calls}", flush=True)
    for rule in RULES:
        print(f"  {rule}: checked={tally.checked[rule]} failed={tally.failed[rule]}", flush=True)
    print(f"report: {out_path.relative_to(ROOT)}", flush=True)
    print(f"OVERALL {'PASS' if overall_ok else 'FAIL'}", flush=True)
    return 0 if overall_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
