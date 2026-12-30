#!/usr/bin/env python
"""Run AMA-Bench pilot sessions with RAG, Episodic, and MEM1.

    python scripts/run_ama.py --mock
    python scripts/run_ama.py --config configs/phase5_ama_dev.yaml --num-episodes 1

Each run writes everything to its own folder outputs/ama__<variant>[__mock]__<timestamp>/
(see runner/output_layout.py).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from agents.episodic_v2.agent import build_episodic_v2_agent, prepare_episodic_config
from agents.episodic_v2.llm_cache import open_cache
from runner.output_layout import assign_output_paths, write_run_info
from agents.mem1.agent import build_mem1_agent
from agents.rag.agent import RAGAgent, build_embedder
from benchmarks.ama_bench import load_ama, write_ama_manifest
from db.index import build_index
from labeling.importance_labels import generate_importance_dataset
from labeling.read_mlp_labels import generate_read_mlp_dataset
from labeling.write_mlp_labels import generate_write_mlp_dataset
from llm.model_registry import (attach_model_registry_metadata, build_model_routing,
                                load_model_registry)
from runner.agent_runs import existing_strategy_runs, freeze_sessions, resolve_model
from runner.experiment_runner import run_phase1


def _resolve_path(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def _refuse_overwrite(paths: list[Path]) -> None:
    existing = [str(path) for path in paths if path.exists()]
    if existing:
        raise SystemExit("Refusing to overwrite existing AMA outputs:\n  " + "\n  ".join(existing))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/phase5_ama_dev.yaml")
    parser.add_argument("--mock", action="store_true",
                        help="mock LLM + hash embedder (tokenizer only; no model weights)")
    parser.add_argument("--num-episodes", type=int, default=None,
                        help="override benchmark.num_episodes")
    parser.add_argument("--output-dir", help="explicit run folder instead of a new outputs/<name>__<timestamp>")
    parser.add_argument("--strategy", choices=("rag", "episodic", "mem1"),
                        help="run only this strategy (may be added to an existing --output-dir)")
    parser.add_argument("--resume", action="store_true",
                        help="with --strategy: continue an interrupted strategy run in --output-dir (reuses finished sessions and turn checkpoints)")
    parser.add_argument("--raw-only", action="store_true",
                        help="write only the raw run folders (no comparisons, SQLite index or label datasets)")
    args = parser.parse_args()

    config_path = _resolve_path(args.config)
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if args.mock:
        config["model"]["generation_backend"] = "mock"
        config["embedding"]["model"] = "hash"
        # A mock run never enables either local or remote judges.
        config.setdefault("evaluation", {})["judge"] = {"enabled": False, "kind": "none", "config": None}
    if args.num_episodes is not None:
        config["benchmark"]["num_episodes"] = args.num_episodes
    if args.strategy:
        config["strategies"] = [args.strategy]
    resolve_model(config, args.strategy, mock=args.mock)

    model_registry = load_model_registry(config, ROOT)
    attach_model_registry_metadata(config, model_registry)
    prepare_episodic_config(config)

    benchmark = config["benchmark"]
    sessions = load_ama(
        _resolve_path(benchmark["data_path"]),
        domains=tuple(benchmark.get("domains", ("TEXT2SQL", "WEB"))),
        max_total_tokens=benchmark.get("max_total_tokens", 32768),
        num_episodes=benchmark.get("num_episodes"),
        seed=benchmark.get("window_seed", 1337),
        session_ids=benchmark.get("session_ids"),
        question_types=tuple(benchmark.get("question_types", ("A", "B", "C", "D"))),
    )
    if not sessions:
        raise SystemExit("No AMA sessions selected; check domains, token cap, and session_ids")

    config_hash = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()[:8]
    run_dir = assign_output_paths(config, args.config, mock=args.mock, output_dir=args.output_dir)
    experiments_root = _resolve_path(config["paths"]["experiments_root"])
    datasets_root = _resolve_path(config["paths"]["datasets_root"])
    db_path = _resolve_path(config["paths"]["db_path"])
    if args.strategy:
        existing = [] if args.resume else existing_strategy_runs(
            experiments_root, "ama_bench", [s.session_id for s in sessions], [args.strategy], config["pilot"]["seeds"])
        if existing:
            raise SystemExit("Refusing to overwrite existing AMA strategy runs:\n  " + "\n  ".join(existing))
        freeze_sessions(experiments_root, [s.session_id for s in sessions], "ama_bench")
    else:
        _refuse_overwrite([experiments_root / "raw", datasets_root, db_path])
    write_run_info(run_dir, config, args.config, config_hash, mock=args.mock, status="started")
    print(f"[ama_bench] run folder: {run_dir}")
    manifest_path = experiments_root / "ama_episode_manifest.json"
    write_ama_manifest(sessions, manifest_path, benchmark)
    model_cfg = config["model"]
    print(f"[ama_bench] {len(sessions)} episodes, config_hash={config_hash}, "
          f"backend={model_cfg['generation_backend']}")
    print("  domain | episode | ingest | qwen_tokens | queries")
    for session in sessions:
        print("  {} | {} | {} | {} | {}".format(
            session.metadata["domain"], session.metadata["episode_id"],
            session.metadata["num_ingest"], session.metadata["serialized_token_count"],
            session.metadata["num_queries"]))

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
        write_comparisons=not (args.strategy or args.raw_only), resume=args.resume and bool(args.strategy),
        judge_llm=routing.for_role("judge"))
    if episodic_cache:
        print(f"[ama] Episodic v2 memory building: {episodic_cache.summary()}")

    failures = []
    print("\n[ama_bench] per-session results (proxy success / token F1):")
    for comparison in comparisons:
        cells = []
        for strategy in config["strategies"]:
            result = comparison[strategy]
            cells.append(f"{strategy}={result['task_success_rate']:.2f}/"
                         f"{result['answer_accuracy']:.2f}"
                         f"{' (FAILED)' if result['status'] != 'EVALUATED' else ''}")
            if result["status"] != "EVALUATED":
                failures.append(result)
        print(f"  {comparison['session_id']}: " + "  ".join(cells) +
              f" -> winner={comparison['winner']}")

    if not args.raw_only:
        build_index(experiments_root, db_path)
        print("\n[ama_bench] datasets:")
        print("  read      ", generate_read_mlp_dataset(experiments_root, datasets_root / "read_mlp"))
        print("  write     ", generate_write_mlp_dataset(experiments_root, datasets_root / "write_mlp"))
        print("  importance", generate_importance_dataset(experiments_root, datasets_root / "importance_scorer"))
    write_run_info(run_dir, config, args.config, config_hash, mock=args.mock,
                   status="failed" if failures else "completed",
                   extra={"failed_strategy_runs": len(failures)})
    print(f"\n[ama_bench] outputs: {run_dir}")
    if failures:
        raise SystemExit(f"{len(failures)} strategy runs failed; see run status.json files")


if __name__ == "__main__":
    main()
