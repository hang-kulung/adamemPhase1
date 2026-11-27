#!/usr/bin/env python
"""Run the LoCoMo comparison (RAG / Episodic / MEM1) and generate the MLP datasets.

    python scripts/run_locomo.py --mock                      # plumbing test, no model download
    python scripts/run_locomo.py                             # dev config (Qwen2.5-0.5B on CPU)
    python scripts/run_locomo.py --config configs/<your>.yaml
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from agents.episodic.agent import EpisodicAgent
from agents.mem1.agent import build_mem1_agent
from agents.rag.agent import RAGAgent, build_embedder
from benchmarks.locomo import load_locomo, write_manifest
from db.index import build_index
from labeling.importance_labels import generate_importance_dataset
from labeling.read_mlp_labels import generate_read_mlp_dataset
from labeling.write_mlp_labels import generate_write_mlp_dataset
from llm.model_registry import (attach_model_registry_metadata, build_model_routing,
                                load_model_registry)
from runner.experiment_runner import run_phase1


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/phase1_locomo_dev.yaml")
    ap.add_argument("--mock", action="store_true", help="mock LLM + hash embedder (no downloads)")
    ap.add_argument("--num-windows", type=int, default=None, help="override benchmark.num_windows")
    ap.add_argument("--strategy", choices=("rag", "episodic", "mem1"),
                    help="run only this strategy and leave comparison JSON untouched")
    ap.add_argument("--baseline-root", help="existing experiments root supplying frozen windows and RAG runs")
    ap.add_argument("--output-root", help="write this run to a separate experiments root")
    args = ap.parse_args()

    config = yaml.safe_load(open(ROOT / args.config))
    baseline_root = (ROOT / args.baseline_root).resolve() if args.baseline_root else None
    if args.strategy and not args.output_root:
        ap.error("--strategy requires --output-root so existing raw artifacts are not overwritten")
    if args.baseline_root and not args.strategy:
        ap.error("--baseline-root is only valid with --strategy")
    if args.strategy and args.output_root:
        output_root = (ROOT / args.output_root).resolve()
        if baseline_root and output_root == baseline_root:
            ap.error("--output-root must differ from --baseline-root")
        config["paths"]["experiments_root"] = str(output_root)
        suffix = output_root.name.removeprefix("experiments_")
        config["paths"]["datasets_root"] = str(ROOT / f"datasets_{suffix}")
        config["paths"]["db_path"] = str(output_root / "experiments.sqlite")
        config["strategies"] = [args.strategy]
    if args.mock:
        config["model"]["generation_backend"] = "mock"
        config["embedding"]["model"] = "hash"
        config["paths"] = {k: v.replace(".sqlite", "_mock.sqlite") if k == "db_path" else v + "_mock"
                           for k, v in config["paths"].items()}
    if args.num_windows is not None:
        config["benchmark"]["num_windows"] = args.num_windows
    model_registry = load_model_registry(config, ROOT)
    attach_model_registry_metadata(config, model_registry)
    config_hash = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()[:8]

    b, m = config["benchmark"], config["model"]
    if baseline_root:
        baseline_manifest = json.load(open(baseline_root / "locomo_window_manifest.json"))
        b.update(baseline_manifest["params"])
        b["session_ids"] = [s["session_id"] for s in baseline_manifest["sessions"]]
        b["num_windows"] = None
    sessions = load_locomo(ROOT / b["data_path"], b["window_sessions"], tuple(b["categories"]), b.get("conv_ids"),
                           b.get("num_windows"), b.get("min_questions", 1), b.get("window_seed", 1337),
                           b.get("session_ids"))
    experiments_root = ROOT / config["paths"]["experiments_root"]
    datasets_root = ROOT / config["paths"]["datasets_root"]
    for session in sessions:
        if args.strategy:
            for seed in config["pilot"]["seeds"]:
                run_target = experiments_root / "raw" / session.benchmark / session.session_id / args.strategy / f"seed{seed}"
                if run_target.exists():
                    ap.error(f"Refusing to overwrite existing strategy run: {run_target}")
    if baseline_root and args.strategy != "rag":
        for session in sessions:
            src = baseline_root / "raw" / session.benchmark / session.session_id / "rag"
            dst = experiments_root / "raw" / session.benchmark / session.session_id / "rag"
            if not src.is_dir():
                ap.error(f"RAG baseline is missing for {session.session_id}: {src}")
            if dst.exists():
                ap.error(f"Refusing to overwrite existing baseline path: {dst}")
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copytree(src, dst)
    write_manifest(sessions, experiments_root / "locomo_window_manifest.json", b)
    print(f"[locomo] {len(sessions)} windows, config_hash={config_hash}, backend={m['generation_backend']}")
    for s in sessions:
        print(f"  {s.session_id}: ingest={s.metadata['num_ingest']} queries={s.metadata['num_queries']} "
              f"{s.metadata['queries_by_category']}")

    routing = build_model_routing(config, ROOT, model_registry)
    llm = routing.for_role("hidden_states")
    embedder = build_embedder(config["embedding"])
    temp, answer_tokens = m.get("temperature", 0.0), m.get("max_new_tokens", 48)

    def agent_builder(strategy: str):
        if strategy == "rag":
            return RAGAgent(routing.for_agent(strategy), embedder, top_k=config["rag"]["top_k"],
                            max_new_tokens=answer_tokens, temperature=temp)
        if strategy == "episodic":
            e = config["episodic"]
            return EpisodicAgent(routing.for_agent(strategy), embedder, e["reflection_interval_turns"],
                                 e["retrieval_weights"], e["top_k"],
                                 answer_tokens, temp, e.get("reflection_max_new_tokens", 200))
        if strategy == "mem1":
            c = config["mem1"]
            return build_mem1_agent(routing.for_agent(strategy), c,
                                    model_registry.content if model_registry else None,
                                    ROOT, config["benchmark"]["name"], temp)
        raise ValueError(strategy)

    comparisons = run_phase1(sessions, config["pilot"]["seeds"], config["strategies"], agent_builder, llm,
                             experiments_root, config, config_hash, config["tool_mode"]["strict"],
                             write_comparisons=args.strategy is None,
                             judge_llm=routing.for_role("judge"))

    print("\n[locomo] per-session results (success rate / mean F1):")
    for c in comparisons:
        cells = "  ".join(f"{s}={c[s]['task_success_rate']:.2f}/{c[s]['answer_accuracy']:.2f}"
                          f"{'' if c[s]['status'] == 'EVALUATED' else '(FAILED)'}" for s in config["strategies"])
        outcome = "comparison skipped" if args.strategy else f"winner={c['winner']}"
        print(f"  {c['session_id']}: {cells} -> {outcome}")

    build_index(experiments_root, ROOT / config["paths"]["db_path"])
    print("\n[locomo] datasets:")
    print("  read      ", generate_read_mlp_dataset(experiments_root, datasets_root / "read_mlp"))
    print("  write     ", generate_write_mlp_dataset(experiments_root, datasets_root / "write_mlp"))
    print("  importance", generate_importance_dataset(experiments_root, datasets_root / "importance_scorer"))


if __name__ == "__main__":
    main()
