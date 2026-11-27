#!/usr/bin/env python
"""MEM1 contract pre-flight over frozen benchmark loader selections.

Mock mode uses a deterministic contract-conforming backend so the gate/report
plumbing can be checked without loading model weights. A real run requires a
configured, non-placeholder model registry and should only be started after the
project owner approves the cost run.
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from agents.mem1.agent import MEM1Agent
from agents.mem1.contract import Mem1Contract
from benchmarks.adamem import load_adamem
from benchmarks.ama_bench import load_ama
from benchmarks.locomo import load_locomo
from benchmarks.memoryagentbench import load_mab
from llm.model_registry import build_model_routing, load_model_registry
from llm.qwen_wrapper import GenerationResult, MockBackend


BENCH_CONFIGS = {
    "locomo": "configs/phase1_locomo_dev.yaml",
    "adamem": "configs/phase1_adamem_dev.yaml",
    "memoryagentbench": "configs/phase1_mab_dev.yaml",
    "ama_bench": "configs/phase1_ama_dev.yaml",
}
VARIANTS = (("folded", "empty"), ("folded", "generic"),
            ("hidden", "empty"), ("hidden", "generic"))


class ContractMockBackend(MockBackend):
    """A scripted, valid responder used only to test the preflight harness."""

    def generate(self, prompt, max_new_tokens, temperature):
        started = time.perf_counter()
        return GenerationResult(
            '<IS>Mock preflight state retaining the observed benchmark information.</IS>'
            '<output>Mock preflight response.</output>',
            (time.perf_counter() - started) * 1000)


def _load_yaml(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as stream:
        value = yaml.safe_load(stream)
    if not isinstance(value, dict):
        raise ValueError(f"Expected a YAML mapping: {path}")
    return value


def _sessions(name: str, config: dict[str, Any]):
    b = config["benchmark"]
    if name == "locomo":
        return load_locomo(ROOT / b["data_path"], b["window_sessions"],
                           tuple(b["categories"]), b.get("conv_ids"), 5,
                           b.get("min_questions", 1), b.get("window_seed", 1337),
                           b.get("session_ids"))
    if name == "adamem":
        return load_adamem(ROOT / b["data_dir"], b.get("subset", "pilot"),
                           b.get("session_ids"))
    if name == "memoryagentbench":
        return load_mab(ROOT / b["data_path"], tuple(b.get("subsets", ("fc_sh", "fc_mh"))),
                        tuple(b.get("context_lengths", (6000, 32000))),
                        b.get("chunk_tokens", 4096), 5, b.get("max_questions", 10),
                        b.get("window_seed", 1337), b.get("session_ids"))
    return load_ama(ROOT / b["data_path"], tuple(b.get("domains", ("TEXT2SQL", "WEB"))),
                    b.get("max_total_tokens", 32768), 5,
                    b.get("window_seed", 1337), b.get("session_ids"),
                    tuple(b.get("question_types", ("A", "B", "C", "D"))))


def _variant_turn(turn, action_visibility: str, tools_mode: str):
    """Copy a turn and apply preflight-only contract input variants."""
    result = copy.deepcopy(turn)
    result.metadata["preflight_tools"] = {"tools": [] if tools_mode == "empty" else [
        {"name": "lookup", "description": "Read-only benchmark lookup tool"}]}
    result.metadata["preflight_action_visibility"] = action_visibility
    # AMA observations serialize recorded action and observation together. The
    # hidden variant removes explicit action-labelled lines for comparison.
    if action_visibility == "hidden" and result.metadata.get("domain"):
        lines = result.observation.splitlines()
        result.observation = "\n".join(line for line in lines
                                         if not line.lstrip().lower().startswith("action:"))
    return result


def _run_case(name: str, sessions, backend, registry_content: dict[str, Any], profile: str, mock: bool,
              action_visibility: str, tools_mode: str) -> dict[str, Any]:
    registry_content = copy.deepcopy(registry_content)
    registry_content["mem1"]["prompt_profile"] = profile
    contract_file = registry_content["mem1"]["contract_file"]
    contract_path = Path(contract_file)
    if not contract_path.is_absolute():
        contract_path = ROOT / contract_path
    contract_data = _load_yaml(contract_path)
    for tag in contract_data["input_tags"]:
        if tag["name"] == "tools":
            tag["default"] = {"tools": [] if tools_mode == "empty" else [
                {"name": "lookup", "description": "Read-only benchmark lookup tool"}]}
    contract = Mem1Contract(contract_data, contract_path)
    all_records: list[dict[str, Any]] = []
    if name == "adamem":
        source_ids = list(dict.fromkeys(s.metadata.get("source_session_id") for s in sessions))[:5]
        selected = []
        for source_id in source_ids:
            selected.append(next(s for s in sessions
                                if s.metadata.get("source_session_id") == source_id))
    else:
        selected = sessions[:5]
    for session in selected:
        agent = MEM1Agent(backend, 512, 512, 0.0, interface="contract_v1_1",
                          contract=contract, prompt_profile=profile, benchmark=name,
                          model_key=registry_content["agents"]["mem1"])
        ingests = [turn for turn in session.turns if turn.role in ("ingest", "turn")][:10]
        queries = [turn for turn in session.turns if turn.role == "query"]
        # Cap the benchmark-wide query sample at ten while ensuring each
        # selected session contributes at least one query when possible.
        all_records.append({"kind": "session_start", "session_id": session.session_id,
                            "ingest_count": len(ingests)})
        for turn in ingests:
            sample = _variant_turn(turn, action_visibility, tools_mode)
            _, generation = agent.observe(sample)
            details = generation.strategy_specific
            all_records.append({"benchmark": name, "session_id": session.session_id,
                                "turn_id": turn.turn_id, "kind": "ingest",
                                **{key: details.get(key) for key in (
                                    "format_ok", "lenient_ok", "n_is", "has_tool_call",
                                    "stray_tool_call_ingest", "state_token_count",
                                    "length_exceeded", "prompt_tokens", "max_context_tokens")},
                                "elapsed_ms": generation.generation_latency_ms,
                                "is_state": details.get("parsed_is", "")})
        remaining_queries = max(0, 10 - sum(row.get("kind") == "query" for row in all_records))
        for turn in queries[:remaining_queries]:
            sample = _variant_turn(turn, action_visibility, tools_mode)
            context, _ = agent.retrieve(sample)
            generation = agent.generate(sample, context)
            details = generation.strategy_specific
            all_records.append({"benchmark": name, "session_id": session.session_id,
                                "turn_id": turn.turn_id, "kind": "query",
                                **{key: details.get(key) for key in (
                                    "format_ok", "lenient_ok", "n_is", "has_output",
                                    "tool_call_at_query", "state_token_count", "length_exceeded",
                                    "prompt_tokens", "max_context_tokens")},
                                "elapsed_ms": generation.generation_latency_ms,
                                "is_state": details.get("parsed_is", "")})
    records = [row for row in all_records if row.get("kind") in {"ingest", "query"}]
    ingest_records = [row for row in records if row["kind"] == "ingest"]
    query_records = [row for row in records if row["kind"] == "query"]
    states = [row.get("is_state", "") for row in ingest_records]
    state_counts = [row.get("state_token_count") or 0 for row in ingest_records]
    strict_ok = [row.get("format_ok") is True for row in records]
    lenient_ok = [row.get("lenient_ok") is True for row in records]
    return {
        "benchmark": name, "profile": profile, "backend": "mock" if mock else "configured",
        "variant": {"action_visibility": action_visibility, "tools": tools_mode},
        "sessions": [s.session_id for s in selected], "ingest_steps": len(ingest_records),
        "query_steps": len(query_records), "strict_format_ok_rate": sum(strict_ok) / len(strict_ok) if strict_ok else 0,
        "lenient_ok_rate": sum(lenient_ok) / len(lenient_ok) if lenient_ok else 0,
        "empty_state_rate": sum(not str(x).strip() for x in states) / len(states) if states else 0,
        "ingest_stray_tool_call_rate": sum(bool(r.get("stray_tool_call_ingest")) for r in ingest_records) / len(ingest_records) if ingest_records else 0,
        "query_tool_call_rate": sum(bool(r.get("tool_call_at_query")) for r in query_records) / len(query_records) if query_records else 0,
        "output_rate": sum(bool(r.get("has_output")) for r in query_records) / len(query_records) if query_records else 0,
        "mean_is_tokens": sum(state_counts) / len(state_counts) if state_counts else 0,
        "max_is_tokens": max(state_counts, default=0),
        "length_exceeded_count": sum(bool(r.get("length_exceeded")) for r in records),
        "mean_step_ms": sum(r.get("elapsed_ms", 0) for r in records) / len(records) if records else 0,
        "gpu_memory_mb": None,
        "example_states": states[:3],
        "_records": records,
    }


def _gate(result: dict[str, Any]) -> str:
    if result["backend"] == "mock":
        return "MOCK_PLUMBING_PASS" if result["ingest_steps"] and result["query_steps"] else "MOCK_PLUMBING_FAIL"
    passed = (result["strict_format_ok_rate"] >= 0.95 and result["empty_state_rate"] <= 0.05
              and result["length_exceeded_count"] == 0)
    return "PASS" if passed else "FAIL"


def _write_report(results: list[dict[str, Any]], output: Path, mock: bool) -> None:
    for result in results:
        result["verdict"] = _gate(result)
    public_results = [{key: value for key, value in result.items() if key != "_records"}
                      for result in results]
    payload = {"schema_version": "mem1_preflight_v1", "mock": mock,
               "gate": {"strict_format_ok_min": 0.95, "empty_state_rate_max": 0.05,
                        "length_exceeded_max": 0}, "results": public_results}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.with_suffix(".json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    rows = ["# MEM1 pre-flight", "", f"Mode: {'mock plumbing' if mock else 'configured model'}", "",
            "| Benchmark | Profile | Action | Tools | Ingest | Queries | Strict format | Empty state | Stray calls | Output | IS tokens mean/max | Length exceeded | Verdict |",
            "|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|"]
    for r in results:
        rows.append("| {benchmark} | {profile} | {action} | {tools} | {ingest_steps} | {query_steps} | {strict_format_ok_rate:.1%} | {empty_state_rate:.1%} | {stray:.1%}/{query_tool_call_rate:.1%} | {output_rate:.1%} | {mean_is_tokens:.1f}/{max_is_tokens} | {length_exceeded_count} | {verdict} |".format(
            **r, action=r["variant"]["action_visibility"], tools=r["variant"]["tools"],
            stray=r["ingest_stray_tool_call_rate"]))
    rows.extend(["", "Stray-call column is ingest/query. Mock results validate harness behavior only; they are not evidence of model compliance.", ""])
    output.with_suffix(".md").write_text("\n".join(rows), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models-file", default="configs/mem1_models.yaml")
    parser.add_argument("--profile", default="tuned", choices=("tuned", "base_instructed"))
    parser.add_argument("--mock", action="store_true", help="run deterministic no-weight plumbing preflight")
    parser.add_argument("--output", default=None,
                        help="report path stem; default outputs/mem1_preflight__<profile>[__mock]__<timestamp>/report")
    parser.add_argument("--benchmarks", nargs="+", choices=tuple(BENCH_CONFIGS), default=list(BENCH_CONFIGS))
    args = parser.parse_args()
    if not args.mock and args.profile == "base_instructed":
        parser.error("base_instructed pre-flight is not enabled until explicitly approved")
    registry_path = Path(args.models_file)
    if not registry_path.is_absolute():
        registry_path = ROOT / registry_path
    registry = load_model_registry({"models_file": str(registry_path)}, ROOT)
    assert registry is not None
    routing_config = {"models_file": str(registry_path),
                      "model": {"generation_backend": "mock" if args.mock else "transformers"},
                      "strategies": ["mem1"]}
    routing = build_model_routing(routing_config, ROOT, registry)
    backend = ContractMockBackend() if args.mock else routing.for_agent("mem1")
    results = []
    for name in args.benchmarks:
        config = _load_yaml(ROOT / BENCH_CONFIGS[name])
        sessions = _sessions(name, config)
        if not sessions:
            raise SystemExit(f"No frozen loader sessions selected for {name}")
        print(f"[{name}] sessions={len(sessions)} selected={min(5, len(sessions))}")
        for action_visibility, tools_mode in VARIANTS:
            result = _run_case(name, sessions, backend, registry.content, args.profile, args.mock,
                               action_visibility, tools_mode)
            print(f"  action={action_visibility} tools={tools_mode}: ingest={result['ingest_steps']} "
                  f"queries={result['query_steps']} strict={result['strict_format_ok_rate']:.1%} "
                  f"verdict={_gate(result)}")
            results.append(result)
    if args.output is None:
        import time
        folder = "__".join(["mem1_preflight", args.profile] + (["mock"] if args.mock else [])
                           + [time.strftime("%Y%m%d-%H%M%S")])
        args.output = f"outputs/{folder}/report"
    _write_report(results, (ROOT / args.output).resolve(), args.mock)
    print(f"[preflight] wrote {(ROOT / args.output).resolve()}.md and .json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
