"""Paths and YAML loading for the adaptive gates."""
from __future__ import annotations

from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = REPO_ROOT / "configs" / "adaptive"
MODEL_DIR = REPO_ROOT / "models" / "adaptive"
READ_MODEL_DIR = MODEL_DIR / "read"
WRITE_MODEL_DIR = MODEL_DIR / "write"
IMPORTANCE_MODEL_DIR = MODEL_DIR / "importance"

SEEDS = (1337, 1338, 1339, 1340, 1341)


def load_yaml(path: Path | str) -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)
