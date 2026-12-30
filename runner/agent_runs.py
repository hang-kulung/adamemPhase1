"""Benchmark runs on the Phase 1 agent models, one strategy per run.

A benchmark config opts in with

    model:
      source: agent_models      # take each strategy's model from configs/agent_models.yaml
      max_new_tokens: 256       # RAG/Episodic answer budget (MEM1 uses mem1.max_new_tokens)
      temperature: 0.0

Such a config needs `--strategy`, because each strategy runs on its own model (MEM1: base
Qwen2.5-7B + LoRA adapter; RAG/Episodic: plain base Qwen2.5-7B) and the Colab server holds one
model at a time. The remote backend loads the right model when the run starts.

The three strategies of one benchmark go into the SAME run folder, one after the other, so the
raw layout stays raw/<benchmark>/<session>/<strategy>/seed<seed>/ as in every earlier run:

    run_locomo.py --config C --strategy mem1     --output-dir outputs/X --raw-only
    run_locomo.py --config C --strategy rag      --output-dir outputs/X --raw-only
    run_locomo.py --config C --strategy episodic --output-dir outputs/X --raw-only

`scripts/run_agent_benchmarks.py` does exactly this for every benchmark. `--raw-only` skips the
derived outputs (comparisons, SQLite index, label datasets, analysis); they can be built later
from the raw folders.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Iterable, Optional

from agents.episodic_v2.agent import episodic_settings
from llm.agent_models import load_agent_models, spec_for_agent

SESSIONS_FILE = "agent_run_sessions.json"
# MEM1 settings copied from configs/agent_models.yaml (agents.mem1) into the run config's `mem1`
# block, so the config hash and config.json record the exact MEM1 behaviour.
MEM1_SETTINGS = ("max_new_tokens", "query_max_new_tokens", "is_state_max_tokens", "ingest_framing")
# Execution-time choice of the MEM1 ingest framing (scripts/run_agent_benchmarks.py --mem1-ingest).
# It is written into the config before hashing, so the two framings never share a config hash.
MEM1_INGEST_ENV = "ADAMEM_MEM1_INGEST_FRAMING"
MEM1_INGEST_FRAMINGS = ("tool_result", "user_observation")


def agent_variant(full: bool, mem1_ingest: Optional[str] = None, variant: Optional[str] = None) -> str:
    """Run-folder variant: agents / agents_full, or the named config variant (e.g.
    agents_chunk512), plus `_obs` for MEM1's user_observation framing (so the two ingest
    framings never share a folder)."""
    base = variant or ("agents_full" if full else "agents")
    return base + ("_obs" if mem1_ingest == "user_observation" else "")


def uses_agent_models(config: dict[str, Any]) -> bool:
    return config.get("model", {}).get("source") == "agent_models"


def resolve_model(config: dict[str, Any], strategy: Optional[str], *, mock: bool) -> None:
    """Replace a `source: agent_models` model block with the model `strategy` runs on.

    Call it after the runner has applied --mock and --strategy, and before hashing the config,
    so the config hash (and the run IDs) record the exact model, adapter hash included."""
    if not uses_agent_models(config):
        return
    if strategy is None:
        raise SystemExit("this config takes its model from configs/agent_models.yaml, so it runs one "
                         "strategy at a time: add --strategy mem1|rag|episodic "
                         "(or use scripts/run_agent_benchmarks.py)")
    block = config["model"]
    agents = load_agent_models(block.get("agent_models_file"))
    model_key = agents["agents"][strategy]["model"]
    common = {"source": "agent_models", "agent_model": model_key,
              "temperature": block.get("temperature", 0.0),
              "max_new_tokens": block.get("max_new_tokens", 256)}
    if strategy == "mem1":
        mem1 = dict(config.get("mem1") or {})
        mem1.update({k: v for k, v in agents["agents"]["mem1"].items() if k in MEM1_SETTINGS})
        framing = os.environ.get(MEM1_INGEST_ENV)
        if framing:
            if framing not in MEM1_INGEST_FRAMINGS:
                raise SystemExit(f"{MEM1_INGEST_ENV}={framing!r}; expected one of {MEM1_INGEST_FRAMINGS}")
            mem1["ingest_framing"] = framing
        config["mem1"] = mem1
    if strategy == "rag" and "memory_order" in agents["agents"]["rag"]:
        # Written only when set, so the config hashes of earlier RAG runs do not change.
        config["rag"] = {**config["rag"], "memory_order": agents["agents"]["rag"]["memory_order"]}
    if strategy == "episodic":
        # Episodic v2 settings come from configs/agent_models.yaml (agents.episodic), like MEM1's. They
        # replace the config's `episodic` block, which in the agent configs still describes the
        # previous version (those files are frozen: runs were made with them).
        config["episodic"] = episodic_settings(agents["agents"]["episodic"])
    if mock:
        config["model"] = {"generation_backend": "mock", "hf_name": "mock", **common}
        return
    spec = spec_for_agent(agents, strategy)
    # "remote" = remote/qwen_server.py (Transformers); "vllm" = a vLLM server (llm/vllm_backend.py).
    backend = "vllm" if spec.get("serving") == "vllm" else "remote"
    config["model"] = {**spec, "generation_backend": backend, **common}


def freeze_sessions(run_dir: Path, session_ids: Iterable[str], benchmark: str) -> None:
    """Make every strategy added to one run folder use the same sessions.

    The first run writes the session list; later runs must select exactly the same one."""
    path = Path(run_dir) / SESSIONS_FILE
    current = {"benchmark": benchmark, "session_ids": list(session_ids)}
    if path.exists():
        saved = json.loads(path.read_text(encoding="utf-8"))
        if saved != current:
            raise SystemExit(f"{path} lists different sessions than this run selects; every strategy in "
                             "one run folder must use the same sessions (same config and options)")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(current, indent=2), encoding="utf-8")


def existing_strategy_runs(experiments_root: Path, benchmark: str, session_ids: Iterable[str],
                           strategies: Iterable[str], seeds: Iterable[int]) -> list[str]:
    """Raw run folders this run would write that already exist."""
    root = Path(experiments_root) / "raw" / benchmark
    return [str(root / sid / strategy / f"seed{seed}")
            for sid in session_ids for strategy in strategies for seed in seeds
            if (root / sid / strategy / f"seed{seed}").exists()]
