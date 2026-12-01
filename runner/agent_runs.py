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
from pathlib import Path
from typing import Any, Iterable, Optional

from llm.agent_models import load_agent_models, spec_for_agent

SESSIONS_FILE = "agent_run_sessions.json"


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
    if mock:
        config["model"] = {"generation_backend": "mock", "hf_name": "mock", **common}
        return
    spec = spec_for_agent(agents, strategy)
    config["model"] = {**spec, "generation_backend": "remote", **common}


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
