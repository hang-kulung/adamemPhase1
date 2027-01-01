"""Stage 2 components: loaded Stage 1 models, the exact token counter, and run settings."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

from agents.adaptive.budget import QwenTokenCounter
from agents.adaptive.config import (CONFIG_DIR, IMPORTANCE_MODEL_DIR, READ_MODEL_DIR,
                                    REPO_ROOT, SEEDS, WRITE_MODEL_DIR, load_yaml)
from agents.adaptive.features_read import ReadFeatures
from agents.adaptive.features_write import WriteFeatures
from agents.adaptive.importance import ImportanceScorer
from agents.adaptive.read_selector import ReadSelector
from agents.adaptive.write_router import WriteRouter


def _resolve(path: str | Path) -> Path:
    p = Path(path)
    return p if p.is_absolute() else REPO_ROOT / p


@dataclass(frozen=True)
class Settings:
    budget_tokens: int
    top_k: int
    recency_decay: float
    episodic_weights: dict
    system_prompt: Path
    answer_max_new_tokens: int
    temperature: float
    prefix_patterns: dict


@dataclass
class Components:
    embedder: Any
    read_features: Any
    write_features: Any
    selector: Any
    router: Any
    scorer: Any
    t_low: float
    t_high: float
    counter: Any


def load_settings(cfg: dict) -> Settings:
    return Settings(
        budget_tokens=int(cfg["budget_tokens"]),
        top_k=int(cfg["top_k"]),
        recency_decay=float(cfg["recency_decay"]),
        episodic_weights={k: float(v) for k, v in cfg["episodic_weights"].items()},
        system_prompt=_resolve(cfg["system_prompt"]),
        answer_max_new_tokens=int(cfg["answer"]["max_new_tokens"]),
        temperature=float(cfg["answer"]["temperature"]),
        prefix_patterns=dict(cfg["prefix"]),
    )


def build_components(cfg: dict, *, embedder: Any = None, selector: Any = None,
                     router: Any = None, scorer: Any = None,
                     counter: Any = None) -> Components:
    """Load the frozen Stage 1 models. Keyword overrides are for tests only."""
    if embedder is None:
        from agents.adaptive.embedder import BGEEmbedder
        e = cfg["embedding"]
        embedder = BGEEmbedder(e["model"], device=e["device"], dim=e["dim"],
                               max_tokens=e["max_tokens"], batch_size=e["batch_size"])
    read_cfg = load_yaml(CONFIG_DIR / "read_features.yaml")
    write_cfg = load_yaml(CONFIG_DIR / "write_features.yaml")
    thresholds = json.loads((IMPORTANCE_MODEL_DIR / "thresholds.json").read_text(encoding="utf-8"))

    def pick(value: Optional[Any], factory):
        return value if value is not None else factory()

    return Components(
        embedder=embedder,
        read_features=ReadFeatures(read_cfg, embedder),
        write_features=WriteFeatures(write_cfg, embedder),
        selector=pick(selector, lambda: ReadSelector(READ_MODEL_DIR)),
        router=pick(router, lambda: WriteRouter(WRITE_MODEL_DIR)),
        scorer=pick(scorer, lambda: ImportanceScorer(IMPORTANCE_MODEL_DIR, SEEDS)),
        t_low=float(thresholds["t_low"]),
        t_high=float(thresholds["t_high"]),
        counter=pick(counter, lambda: QwenTokenCounter(_resolve(cfg["tokenizer"]["tokenizer_json"]))),
    )
