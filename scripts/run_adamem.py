#!/usr/bin/env python
"""Run the AdaMem conversational-memory benchmark through the shared Phase 1 loop.

Each run writes everything to its own folder outputs/adamem__<variant>[__mock]__<timestamp>/
(see runner/output_layout.py).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from agents.episodic_v2.agent import build_episodic_v2_agent, prepare_episodic_config
from agents.episodic_v2.llm_cache import open_cache
from runner.output_layout import assign_output_paths, write_run_info
from agents.mem1.agent import build_mem1_agent
from agents.rag.agent import RAGAgent, build_embedder
from benchmarks.adamem import load_adamem, write_manifest
from db.index import build_index
from labeling.importance_labels import generate_importance_dataset
from labeling.read_mlp_labels import generate_read_mlp_dataset
from labeling.write_mlp_labels import generate_write_mlp_dataset
from llm.model_registry import (attach_model_registry_metadata, build_model_routing,
                                load_model_registry)
from runner.agent_runs import existing_strategy_runs, freeze_sessions, resolve_model
from runner.experiment_runner import run_phase1
from scripts.analyze_adamem import write_analysis


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/phase5_adamem_dev.yaml")
    parser.add_argument("--mock", action="store_true", help="use mock LLM and hash embeddings")
    parser.add_argument("--subset", choices=("main", "pilot"), help="override configured subset")
    parser.add_argument("--session-ids", nargs="+", help="source session IDs, e.g. S001 S002")
    parser.add_argument("--output-dir", help="explicit run folder instead of a new outputs/<name>__<timestamp>")
    parser.add_argument("--strategy", choices=("rag", "episodic", "mem1"),
                        help="run only this strategy (may be added to an existing --output-dir)")
    parser.add_argument("--resume", action="store_true",
                        help="with --strategy: continue an interrupted strategy run in --output-dir (reuses finished sessions and turn checkpoints)")
    parser.add_argument("--raw-only", action="store_true",
                        help="write only the raw run folders (no comparisons, SQLite index, datasets or analysis)")
    args = parser.parse_args()

    config = yaml.safe_load((ROOT / args.config).read_text(encoding="utf-8"))
    if args.mock:
        config["model"]["generation_backend"] = "mock"
        config["embedding"]["model"] = "hash"
    if args.strategy:
        config["strategies"] = [args.strategy]
    resolve_model(config, args.strategy, mock=args.mock)
    benchmark = config["benchmark"]
    subset = args.subset or benchmark["subset"]
    benchmark["subset"] = subset
    data_dir = ROOT / benchmark["data_dir"]
    sessions = load_adamem(data_dir, subset, args.session_ids or benchmark.get("session_ids"))
    benchmark["session_ids"] = sorted({s.metadata["source_session_id"] for s in sessions})
    model_registry = load_model_registry(config, ROOT)
    attach_model_registry_metadata(config, model_registry)
    prepare_episodic_config(config)
    config_hash = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()[:8]
    run_dir = assign_output_paths(config, args.config, mock=args.mock, output_dir=args.output_dir)
    experiments_root = Path(config["paths"]["experiments_root"])
    datasets_root = Path(config["paths"]["datasets_root"])
    conflicts = []
    manifest_path = experiments_root / "adamem_task_manifest.json"
    if args.strategy:
        conflicts = [] if args.resume else existing_strategy_runs(
            experiments_root, "adamem", [s.session_id for s in sessions], [args.strategy], config["pilot"]["seeds"])
        if conflicts:
            parser.error("this strategy already has results in the run folder: " + ", ".join(conflicts[:5]))
        freeze_sessions(experiments_root, [s.session_id for s in sessions], "adamem")
    else:
        if manifest_path.exists():
            conflicts.append(str(manifest_path))
        if (ROOT / config["paths"]["db_path"]).exists():
            conflicts.append(str(ROOT / config["paths"]["db_path"]))
        if datasets_root.exists():
            conflicts.append(str(datasets_root))
        conflicts += existing_strategy_runs(experiments_root, "adamem", [s.session_id for s in sessions],
                                            config["strategies"], config["pilot"]["seeds"])
        if conflicts:
            parser.error("output paths already contain results; choose a new --output-dir: "
                         + ", ".join(conflicts[:5]))
    write_run_info(run_dir, config, args.config, config_hash, mock=args.mock, status="started")
    write_manifest(sessions, data_dir, manifest_path, subset)
    print(f"[adamem] run folder: {run_dir}")

    routing = build_model_routing(config, ROOT, model_registry)
    llm = routing.for_role("hidden_states")
    embedder = build_embedder(config["embedding"])
    model = config["model"]
    temperature, answer_tokens = model.get("temperature", 0.0), model.get("max_new_tokens", 64)

    episodic_cache = open_cache(config, ROOT) if "episodic" in config["strategies"] else None

    def agent_builder(strategy: str):
        if strategy == "rag":
            return RAGAgent(routing.for_agent(strategy), embedder,
                            config["rag"]["top_k"], answer_tokens, temperature,
                            memory_order=config["rag"].get("memory_order", "rank"))
        if strategy == "episodic":
            return build_episodic_v2_agent(routing.for_agent(strategy), embedder, config["episodic"],
                                           episodic_cache, answer_tokens, temperature)
        if strategy == "mem1":
            m = config["mem1"]
            return build_mem1_agent(routing.for_agent(strategy), m,
                                    model_registry.content if model_registry else None,
                                    ROOT, config["benchmark"]["name"], temperature)
        raise ValueError(f"Unknown strategy: {strategy}")

    comparisons = run_phase1(
        sessions, config["pilot"]["seeds"], config["strategies"], agent_builder, llm,
        experiments_root, config, config_hash, config["tool_mode"]["strict"],
        write_comparisons=not (args.strategy or args.raw_only), resume=args.resume and bool(args.strategy),
        judge_llm=routing.for_role("judge"))
    if episodic_cache:
        print(f"[adamem] Episodic v2 memory building: {episodic_cache.summary()}")
    winners = {name: sum(c["winner"] == name for c in comparisons) for name in config["strategies"]}
    print(f"[adamem] subset={subset} source_sessions={len({s.metadata['source_session_id'] for s in sessions})} "
          f"tasks={len(sessions)} config_hash={config_hash} backend={model['generation_backend']}")
    print(f"[adamem] per-task comparison winners: {winners}; ties={sum(c['winner'] == 'tie' for c in comparisons)}")

    if not args.raw_only:
        build_index(experiments_root, ROOT / config["paths"]["db_path"])
        generate_read_mlp_dataset(experiments_root, datasets_root / "read_mlp")
        generate_write_mlp_dataset(experiments_root, datasets_root / "write_mlp")
        generate_importance_dataset(experiments_root, datasets_root / "importance_scorer")
        write_analysis(experiments_root)
    failed = sum(c[s]["status"] != "EVALUATED" for c in comparisons for s in config["strategies"])
    write_run_info(run_dir, config, args.config, config_hash, mock=args.mock,
                   status="failed" if failed else "completed", extra={"failed_strategy_runs": failed})
    print(f"[adamem] outputs: {run_dir}")


if __name__ == "__main__":
    main()
