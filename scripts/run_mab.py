#!/usr/bin/env python
"""Run the MemoryAgentBench FactConsolidation comparison (RAG / Episodic / MEM1).

    python scripts/run_mab.py --mock
    python scripts/run_mab.py --config configs/phase5_mab_dev.yaml --num-contexts 1
    python scripts/run_mab.py --config <same config> --resume --output-dir outputs/<existing run folder>

Each run writes everything to its own folder outputs/mab__<variant>[__mock]__<timestamp>/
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
from benchmarks.memoryagentbench import load_mab, write_mab_manifest
from db.index import build_index
from labeling.importance_labels import generate_importance_dataset
from labeling.read_mlp_labels import generate_read_mlp_dataset
from labeling.write_mlp_labels import generate_write_mlp_dataset
from llm.model_registry import (attach_model_registry_metadata, build_model_routing,
                                load_model_registry)
from runner.agent_runs import existing_strategy_runs, freeze_sessions, resolve_model
from runner.experiment_runner import experiment_id, run_phase1


def _resolve_path(value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def _refuse_overwrite(paths: list[Path]) -> None:
    existing = [str(path) for path in paths if path.exists()]
    if existing:
        raise SystemExit("Refusing to overwrite existing MAB outputs:\n  " + "\n  ".join(existing))


def _validate_resume_manifest(manifest_path: Path, sessions, benchmark: dict) -> None:
    if not manifest_path.is_file():
        raise SystemExit(f"Cannot resume: missing selection manifest {manifest_path}")
    existing = json.loads(manifest_path.read_text(encoding="utf-8"))
    expected_sessions = [{"session_id": s.session_id, "conv_id": s.metadata["conv_id"],
                          "source": s.metadata["source"], "subset": s.metadata["subset"],
                          "context_len": s.metadata["context_len"],
                          "num_ingest": s.metadata["num_ingest"],
                          "num_queries": s.metadata["num_queries"]} for s in sessions]
    if existing.get("params") != benchmark or existing.get("sessions") != expected_sessions:
        raise SystemExit("Cannot resume: current benchmark selection/config differs from the saved manifest")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/phase5_mab_dev.yaml")
    ap.add_argument("--mock", action="store_true", help="mock LLM + hash embedder; no model downloads")
    ap.add_argument("--resume", action="store_true",
                    help="reuse completed strategy runs; restart an interrupted strategy from its first turn")
    ap.add_argument("--output-dir", help="explicit run folder (required with --resume)")
    ap.add_argument("--num-contexts", type=int, default=None,
                    help="override benchmark.num_contexts; identical SH/MH rows share one context")
    ap.add_argument("--strategy", choices=("rag", "episodic", "mem1"),
                    help="run only this strategy (may be added to an existing --output-dir)")
    ap.add_argument("--raw-only", action="store_true",
                    help="write only the raw run folders (no comparisons, SQLite index or label datasets)")
    args = ap.parse_args()
    if args.resume and not args.output_dir:
        ap.error("--resume needs --output-dir pointing at the run folder to continue")

    config_path = _resolve_path(args.config)
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if args.mock:
        config["model"]["generation_backend"] = "mock"
        config["embedding"]["model"] = "hash"
    if args.num_contexts is not None:
        config["benchmark"]["num_contexts"] = args.num_contexts
    if args.strategy:
        config["strategies"] = [args.strategy]
    resolve_model(config, args.strategy, mock=args.mock)

    model_registry = load_model_registry(config, ROOT)
    attach_model_registry_metadata(config, model_registry)
    prepare_episodic_config(config)
    config_hash = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()[:8]
    run_dir = assign_output_paths(config, args.config, mock=args.mock, output_dir=args.output_dir)
    benchmark = config["benchmark"]
    sessions = load_mab(
        _resolve_path(benchmark["data_path"]),
        subsets=tuple(benchmark.get("subsets", ("fc_sh", "fc_mh"))),
        context_lengths=tuple(benchmark.get("context_lengths", (6000, 32000))),
        chunk_tokens=benchmark.get("chunk_tokens", 4096),
        num_contexts=benchmark.get("num_contexts"),
        max_questions=benchmark.get("max_questions"),
        seed=benchmark.get("window_seed", 1337),
        session_ids=benchmark.get("session_ids"),
        prompt_variant=benchmark.get("prompt_variant"),
        strategy=args.strategy,
    )
    if not sessions:
        raise SystemExit("No MAB sessions selected; check subsets, context_lengths, and session_ids")

    experiments_root = _resolve_path(config["paths"]["experiments_root"])
    datasets_root = _resolve_path(config["paths"]["datasets_root"])
    db_path = _resolve_path(config["paths"]["db_path"])
    manifest_path = experiments_root / "mab_context_manifest.json"
    if args.resume:
        if experiments_root.exists():
            _validate_resume_manifest(manifest_path, sessions, benchmark)
        elif datasets_root.exists() or db_path.exists():
            raise SystemExit("Cannot resume: dataset/DB outputs exist but the experiment root is missing")
        else:
            write_mab_manifest(sessions, manifest_path, benchmark)
    elif args.strategy:
        existing = existing_strategy_runs(experiments_root, "memoryagentbench", [s.session_id for s in sessions],
                                          [args.strategy], config["pilot"]["seeds"])
        if existing:
            raise SystemExit("Refusing to overwrite existing MAB strategy runs:\n  " + "\n  ".join(existing))
        freeze_sessions(experiments_root, [s.session_id for s in sessions], "memoryagentbench")
        write_mab_manifest(sessions, manifest_path, benchmark)
    else:
        _refuse_overwrite([experiments_root / "raw", datasets_root, db_path])
        write_mab_manifest(sessions, manifest_path, benchmark)
    write_run_info(run_dir, config, args.config, config_hash, mock=args.mock,
                   status="started", extra={"resumed": bool(args.resume)})
    print(f"[memoryagentbench] run folder: {run_dir}")
    model_cfg = config["model"]
    print(f"[memoryagentbench] {len(sessions)} sessions, "
          f"{len({s.metadata['conv_id'] for s in sessions})} unique contexts, "
          f"config_hash={config_hash}, backend={model_cfg['generation_backend']}")
    for session in sessions:
        print(f"  {session.session_id}: ingest={session.metadata['num_ingest']} "
              f"queries={session.metadata['num_queries']} subset={session.metadata['subset']} "
              f"context_len={session.metadata['context_len']}")

    all_runs_evaluated = bool(args.resume)
    if all_runs_evaluated:
        for session in sessions:
            for seed in config["pilot"]["seeds"]:
                for strategy in config["strategies"]:
                    strategy_dir = (experiments_root / "raw" / session.benchmark / session.session_id
                                    / strategy / f"seed{seed}")
                    try:
                        status = json.loads((strategy_dir / "status.json").read_text(encoding="utf-8"))
                        saved_config = json.loads((strategy_dir / "config.json").read_text(encoding="utf-8"))
                    except (OSError, json.JSONDecodeError):
                        all_runs_evaluated = False
                        break
                    expected_id = experiment_id(session.benchmark, session.session_id, strategy,
                                                seed, config_hash)
                    if status.get("status") != "EVALUATED" or saved_config.get("experiment_id") != expected_id:
                        all_runs_evaluated = False
                        break
                if not all_runs_evaluated:
                    break
            if not all_runs_evaluated:
                break
    if all_runs_evaluated:
        print("[resume] all strategy runs are already evaluated; skipping model loading", flush=True)
        routing = None
        llm = embedder = None
    else:
        routing = build_model_routing(config, ROOT, model_registry)
        llm = routing.for_role("hidden_states")
        embedder = build_embedder(config["embedding"])
    temperature = model_cfg.get("temperature", 0.0)
    answer_tokens = model_cfg.get("max_new_tokens", 48)

    episodic_cache = open_cache(config, ROOT) if "episodic" in config["strategies"] else None

    def agent_builder(strategy: str):
        if strategy == "rag":
            return RAGAgent(routing.for_agent(strategy), embedder, top_k=config["rag"]["top_k"],
                            max_new_tokens=answer_tokens, temperature=temperature,
                            memory_order=config["rag"].get("memory_order", "rank"))
        if strategy == "episodic":
            return build_episodic_v2_agent(routing.for_agent(strategy), embedder, config["episodic"],
                                           episodic_cache, answer_tokens, temperature)
        if strategy == "mem1":
            params = config["mem1"]
            return build_mem1_agent(routing.for_agent(strategy), params,
                                    model_registry.content if model_registry else None,
                                    ROOT, config["benchmark"]["name"], temperature)
        raise ValueError(f"Unknown strategy: {strategy}")

    comparisons = run_phase1(
        sessions, config["pilot"]["seeds"], config["strategies"], agent_builder, llm,
        experiments_root, config, config_hash, config["tool_mode"]["strict"],
        write_comparisons=not (args.strategy or args.raw_only), resume=args.resume, progress=True,
        judge_llm=routing.for_role("judge") if routing is not None else None)
    if episodic_cache:
        print(f"[mab] Episodic v2 memory building: {episodic_cache.summary()}")

    failures = []
    print("\n[memoryagentbench] per-session results (success rate / mean accuracy):")
    for comparison in comparisons:
        cells = []
        for strategy in config["strategies"]:
            result = comparison[strategy]
            cells.append(f"{strategy}={result['task_success_rate']:.2f}/"
                         f"{result['answer_accuracy']:.2f}"
                         f"{'' if result['status'] == 'EVALUATED' else '(FAILED)'}")
            if result["status"] != "EVALUATED":
                failures.append((comparison["session_id"], strategy, result.get("error")))
        print(f"  {comparison['session_id']}: {'  '.join(cells)} -> winner={comparison['winner']}")
    if failures:
        write_run_info(run_dir, config, args.config, config_hash, mock=args.mock, status="failed",
                       extra={"failed_strategy_runs": len(failures)})
        raise RuntimeError(f"MAB runs failed: {failures}")

    if not args.raw_only:
        db_path.parent.mkdir(parents=True, exist_ok=True)
        build_index(experiments_root, db_path)
        print("\n[memoryagentbench] label datasets:")
        print("  read      ", generate_read_mlp_dataset(experiments_root, datasets_root / "read_mlp"))
        print("  write     ", generate_write_mlp_dataset(experiments_root, datasets_root / "write_mlp"))
        print("  importance", generate_importance_dataset(experiments_root, datasets_root / "importance_scorer"))
    write_run_info(run_dir, config, args.config, config_hash, mock=args.mock, status="completed",
                   extra={"failed_strategy_runs": 0})
    print(f"\n[memoryagentbench] outputs: {run_dir}")


if __name__ == "__main__":
    main()
