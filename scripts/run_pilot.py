#!/usr/bin/env python
"""
Pilot runner — Stages A, B, C from the plan, using MockBackend so this is
runnable in any environment (no GPU / no HF network access needed).

This validates: canonical schema -> agents -> tool replay -> logging ->
evaluation -> comparison -> label generation, end-to-end, WITHOUT calling
real Qwen. The exact same code path runs against QwenBackend once you swap
`_backend_override` (see llm/qwen_wrapper.py::build_backend) — infra
correctness here is a precondition for trusting the real run, not a
substitute for it.

Usage:
    python scripts/run_pilot.py
"""
from __future__ import annotations

import hashlib
import json
from logging import root
import sys
import argparse
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).parent.parent))

from agents.episodic.agent import EpisodicAgent
from agents.episodic.importance import importance_rule_metadata
from agents.mem1.agent import MEM1Agent
from agents.rag.agent import RAGAgent
from benchmarks.pilot_synthetic import build_pilot_sessions
from db.index import build_index
from labeling.importance_labels import generate_importance_dataset
from labeling.read_mlp_labels import generate_read_mlp_dataset
from labeling.write_mlp_labels import generate_write_mlp_dataset
from llm.qwen_wrapper import build_backend
from agents.rag.agent import build_embedder
from runner.experiment_runner import run_phase1
from runner.output_layout import assign_output_paths


def main() -> None:
    root = Path(__file__).parent.parent
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/phase1_dev.yaml")
    ap.add_argument("--mock", action="store_true")
    args = ap.parse_args()

    config_path = root / args.config
    with open(config_path) as f:
        config = yaml.safe_load(f)
    if args.mock:
        config["model"]["generation_backend"] = "mock"

    config.setdefault("benchmark", {}).setdefault("name", "pilot_synthetic")
    importance_rule_metadata(config, root)
    config_hash = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()[:8]
    run_dir = assign_output_paths(config, args.config, mock=args.mock)
    print(f"[pilot] run folder: {run_dir}")

    # Force mock backend for this dry-run (real pilot run: drop this override
    # and ensure a GPU-equipped machine + `pip install transformers bitsandbytes`).
    # config["_backend_override"] = "mock"
    embedder = build_embedder(config["embedding"])
    llm = build_backend(config)
    print(f"[pilot] LLM backend: {type(llm).__name__} (config_hash={config_hash})")

    def agent_builder(strategy: str):
        if strategy == "rag":
            return RAGAgent(llm, embedder=embedder, top_k=config["episodic"]["top_k"])
        if strategy == "episodic":
            return EpisodicAgent(
                llm,
                embedder=embedder,
                reflection_interval_turns=config["episodic"]["reflection_interval_turns"],
                retrieval_weights=config["episodic"]["retrieval_weights"],
                top_k=config["episodic"]["top_k"],
                importance_config=config["episodic"].get("importance"),
                benchmark=config["benchmark"].get("name"),
            )
        if strategy == "mem1":
            return MEM1Agent(llm, is_state_max_tokens=config["mem1"]["is_state_max_tokens"])
        raise ValueError(f"Unknown strategy: {strategy}")

    sessions = build_pilot_sessions()
    print(f"[pilot] Loaded {len(sessions)} synthetic pilot sessions")

    experiments_root = Path(config["paths"]["experiments_root"])
    datasets_root = Path(config["paths"]["datasets_root"])
    comparisons = run_phase1(
        sessions=sessions,
        seeds=config["pilot"]["seeds"],
        strategies=config["strategies"],
        agent_builder=agent_builder,
        llm=llm,
        experiments_root=experiments_root,
        config=config,
        config_hash=config_hash,
        tool_strict=config["tool_mode"]["strict"],
    )

    print(f"\n[pilot] Ran {len(comparisons)} session/seed comparisons:")
    for c in comparisons:
        print(f"  {c['session_id']}: winner={c['winner']} "
              f"(rag_success={c['rag']['task_success_rate']}, "
              f"episodic_success={c['episodic']['task_success_rate']}, "
              f"mem1_success={c['mem1']['task_success_rate']})")

    print("\n[pilot] Building SQLite experiment index...")
    build_index(experiments_root, Path(config["paths"]["db_path"]))

    print("\n[pilot] Generating labeled datasets from raw artifacts (Stage C dry run — NO model calls) ...")
    read_path = generate_read_mlp_dataset(experiments_root, datasets_root / "read_mlp")
    write_path = generate_write_mlp_dataset(experiments_root, datasets_root / "write_mlp")
    imp_path = generate_importance_dataset(experiments_root, datasets_root / "importance_scorer")

    print(f"  Read MLP dataset:        {read_path}")
    print(f"  Write MLP dataset:       {write_path}")
    print(f"  Importance dataset:      {imp_path}")

    print("\n[pilot] Done. Inspect experiments/raw/**, experiments/processed/**, and datasets/** .")


if __name__ == "__main__":
    main()
