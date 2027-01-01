"""Write router: seed-averaged P(write to episodic) on standardised w01..w16.

Frozen rule: write to episodic when p_epi > threshold (strict), as in write_mlp/train/metrics.py.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from .config import WRITE_MODEL_DIR, load_yaml
from .features_write import FEATURES
from .mlp import load_seed_models, mean_softmax


class WriteRouter:
    def __init__(self, model_dir: Path = WRITE_MODEL_DIR):
        model_dir = Path(model_dir)
        scaler = json.loads((model_dir / "scaler.json").read_text(encoding="utf-8"))["mlp"]
        if list(scaler["feature_order"]) != FEATURES:
            raise ValueError("write scaler feature order does not match FEATURES")
        self.mean = np.asarray(scaler["mean"], dtype=np.float64)
        self.std = np.asarray(scaler["std"], dtype=np.float64)
        self.threshold = float(load_yaml(model_dir / "config.yaml")["threshold"])
        self.models = load_seed_models(model_dir, "mlp_seed{seed}.pt")

    def p_epi(self, X) -> np.ndarray:
        """X: (n, 16) rows in FEATURES order. Returns (n,) probabilities."""
        Z = (np.asarray(X, dtype=np.float64) - self.mean) / self.std
        return mean_softmax(self.models, torch.tensor(Z, dtype=torch.float32))[:, 1]

    def to_episodic(self, X) -> np.ndarray:
        return self.p_epi(X) > self.threshold
