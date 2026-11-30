"""Read configs/agent_models.yaml: which model each Phase 1 agent uses, as a model spec."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

import yaml

from llm.model_spec import normalize_model_spec
from llm.qwen_wrapper import ADAPTER_WEIGHTS_FILE, file_sha256

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG = ROOT / "configs" / "agent_models.yaml"
STRATEGIES = ("mem1", "rag", "episodic")


def load_agent_models(path: Optional[str | Path] = None) -> dict[str, Any]:
    with open(path or DEFAULT_CONFIG, encoding="utf-8") as f:
        config = yaml.safe_load(f)
    for strategy, settings in config["agents"].items():
        if settings["model"] not in config["models"]:
            raise ValueError(f"agent {strategy!r} uses unknown model {settings['model']!r}")
    return config


def model_spec(config: dict[str, Any], model_key: str, root: Path = ROOT) -> dict[str, Any]:
    """Full spec for one model. The adapter hash is computed from the local file, so the
    server can prove it loaded exactly the weights this machine has."""
    entry = dict(config["models"][model_key])
    spec = {"name": model_key, **entry}
    if spec.get("adapter_path"):
        weights = root / spec["adapter_path"] / ADAPTER_WEIGHTS_FILE
        if not weights.is_file():
            raise FileNotFoundError(f"{model_key}: adapter weights not found at {weights}")
        spec["adapter_sha256"] = file_sha256(weights)
    return normalize_model_spec(spec)


def spec_for_agent(config: dict[str, Any], strategy: str, root: Path = ROOT) -> dict[str, Any]:
    return model_spec(config, config["agents"][strategy]["model"], root)
