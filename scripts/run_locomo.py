#!/usr/bin/env python
"""Run the LoCoMo comparison (RAG / Episodic / MEM1) and generate the MLP datasets.

    python scripts/run_locomo.py --mock                      # plumbing test, no model download
    python scripts/run_locomo.py                             # dev config (Qwen2.5-0.5B on CPU)
    python scripts/run_locomo.py --config configs/<your>.yaml
    python scripts/run_locomo.py --config configs/phase1_locomo_agents.yaml --strategy mem1 \
        --output-dir outputs/<run> --raw-only      # agent models: one strategy per run (runner/agent_runs.py)

Each run writes everything to its own folder outputs/locomo__<variant>[__mock]__<timestamp>/
(see runner/output_layout.py).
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


from agents.episodic_v2.agent import build_episodic_v2_agent, prepare_episodic_config
from agents.episodic_v2.llm_cache import open_cache
from agents.mem1.agent import build_mem1_agent
from agents.rag.agent import RAGAgent, build_embedder
from benchmarks.locomo import load_locomo, write_manifest
from db.index import build_index
from labeling.importance_labels import generate_importance_dataset
from labeling.read_mlp_labels import generate_read_mlp_dataset
from labeling.write_mlp_labels import generate_write_mlp_dataset
from llm.model_registry import (attach_model_registry_metadata, build_model_routing,
                                load_model_registry)
from runner.agent_runs import existing_strategy_runs, freeze_sessions, resolve_model
from runner.experiment_runner import run_phase1
from runner.output_layout import assign_output_paths, write_run_info


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/phase5_locomo_dev.yaml")
    ap.add_argument("--mock", action="store_true", help="mock LLM + hash embedder (no downloads)")
    ap.add_argument("--num-windows", type=int, default=None, help="override benchmark.num_windows")
    ap.add_argument("--strategy", choices=("rag", "episodic", "mem1"),
                    help="run only this strategy and leave comparison JSON untouched")
    ap.add_argument("--baseline-root", help="existing outputs/<run> folder supplying frozen windows and RAG runs")
    ap.add_argument("--output-dir", help="explicit run folder instead of a new outputs/<name>__<timestamp>")
    ap.add_argument("--resume", action="store_true",
                    help="with --strategy: continue an interrupted strategy run in --output-dir (reuses finished sessions and turn checkpoints)")
    ap.add_argument("--raw-only", action="store_true",
                    help="write only the raw run folders (no comparisons, SQLite index or label datasets)")
    args = ap.parse_args()

    config = yaml.safe_load(open(ROOT / args.config))
    baseline_root = (ROOT / args.baseline_root).resolve() if args.baseline_root else None
    if args.baseline_root and not args.strategy:
        ap.error("--baseline-root is only valid with --strategy")
    if args.strategy:
        config["strategies"] = [args.strategy]
    if args.mock:
        config["model"]["generation_backend"] = "mock"
        config["embedding"]["model"] = "hash"
    if args.num_windows is not None:
        config["benchmark"]["num_windows"] = args.num_windows
    resolve_model(config, args.strategy, mock=args.mock)
    model_registry = load_model_registry(config, ROOT)
    attach_model_registry_metadata(config, model_registry)
    prepare_episodic_config(config)
    config_hash = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()[:8]
    run_dir = assign_output_paths(config, args.config, mock=args.mock, output_dir=args.output_dir)
    if baseline_root and run_dir == baseline_root:
        ap.error("the run folder must differ from --baseline-root")
    if (run_dir / "raw").exists() and not args.strategy:
        ap.error(f"Refusing to overwrite existing run folder: {run_dir}")
    write_run_info(run_dir, config, args.config, config_hash, mock=args.mock, status="started")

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
    if args.strategy:
        existing = [] if args.resume else existing_strategy_runs(
            experiments_root, "locomo", [s.session_id for s in sessions], [args.strategy], config["pilot"]["seeds"])
        if existing:
            ap.error(f"Refusing to overwrite existing strategy run: {existing[0]}")
        freeze_sessions(experiments_root, [s.session_id for s in sessions], "locomo")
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
    print(f"[locomo] run folder: {run_dir}")
    for s in sessions:
        print(f"  {s.session_id}: ingest={s.metadata['num_ingest']} queries={s.metadata['num_queries']} "
              f"{s.metadata['queries_by_category']}")

    routing = build_model_routing(config, ROOT, model_registry)
    llm = routing.for_role("hidden_states")
    embedder = build_embedder(config["embedding"])
    temp, answer_tokens = m.get("temperature", 0.0), m.get("max_new_tokens", 48)

    episodic_cache = open_cache(config, ROOT) if "episodic" in config["strategies"] else None

    def agent_builder(strategy: str):
        if strategy == "rag":
            return RAGAgent(routing.for_agent(strategy), embedder, top_k=config["rag"]["top_k"],
                            max_new_tokens=answer_tokens, temperature=temp,
                            memory_order=config["rag"].get("memory_order", "rank"))
        if strategy == "episodic":
            return build_episodic_v2_agent(routing.for_agent(strategy), embedder, config["episodic"],
                                           episodic_cache, answer_tokens, temp)
        if strategy == "mem1":
            c = config["mem1"]
            return build_mem1_agent(routing.for_agent(strategy), c,
                                    model_registry.content if model_registry else None,
                                    ROOT, config["benchmark"]["name"], temp)
        raise ValueError(strategy)

    comparisons = run_phase1(sessions, config["pilot"]["seeds"], config["strategies"], agent_builder, llm,
                             experiments_root, config, config_hash, config["tool_mode"]["strict"],
                             write_comparisons=args.strategy is None and not args.raw_only,
                             resume=args.resume and bool(args.strategy),
                             judge_llm=routing.for_role("judge"))
    if episodic_cache:
        print(f"[locomo] Episodic v2 memory building: {episodic_cache.summary()}")

    print("\n[locomo] per-session results (success rate / mean F1):")
    for c in comparisons:
        cells = "  ".join(f"{s}={c[s]['task_success_rate']:.2f}/{c[s]['answer_accuracy']:.2f}"
                          f"{'' if c[s]['status'] == 'EVALUATED' else '(FAILED)'}" for s in config["strategies"])
        outcome = "comparison skipped" if args.strategy else f"winner={c['winner']}"
        print(f"  {c['session_id']}: {cells} -> {outcome}")

    if not args.raw_only:
        build_index(experiments_root, ROOT / config["paths"]["db_path"])
        print("\n[locomo] datasets:")
        print("  read      ", generate_read_mlp_dataset(experiments_root, datasets_root / "read_mlp"))
        print("  write     ", generate_write_mlp_dataset(experiments_root, datasets_root / "write_mlp"))
        print("  importance", generate_importance_dataset(experiments_root, datasets_root / "importance_scorer"))
    failed = sum(c[s]["status"] != "EVALUATED" for c in comparisons for s in config["strategies"])
    write_run_info(run_dir, config, args.config, config_hash, mock=args.mock,
                   status="failed" if failed else "completed", extra={"failed_strategy_runs": failed})
    print(f"\n[locomo] outputs: {run_dir}")


if __name__ == "__main__":
    main()
