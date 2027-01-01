"""Read selector: seed-averaged softmax over (rag, epi, mem1) on standardised f01..f20."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from .config import READ_MODEL_DIR
from .features_read import FEATURES
from .mlp import load_seed_models, mean_softmax

CLASSES = ("rag", "epi", "mem1")


class ReadSelector:
    def __init__(self, model_dir: Path = READ_MODEL_DIR):
        scaler = json.loads((Path(model_dir) / "scaler.json").read_text(encoding="utf-8"))
        if list(scaler["feature_order"]) != FEATURES:
            raise ValueError("read scaler feature order does not match FEATURES")
        self.mean = np.asarray(scaler["mean"], dtype=np.float64)
        self.std = np.asarray(scaler["std"], dtype=np.float64)
        self.models = load_seed_models(model_dir, "mlp_seed{seed}.pt")

    def probabilities(self, X) -> np.ndarray:
        """X: (n, 20) rows in FEATURES order. Returns (n, 3) over CLASSES."""
        Z = (np.asarray(X, dtype=np.float64) - self.mean) / self.std
        return mean_softmax(self.models, torch.tensor(Z, dtype=torch.float32))

    def predict(self, X) -> list[str]:
        return [CLASSES[i] for i in self.probabilities(X).argmax(axis=1)]
