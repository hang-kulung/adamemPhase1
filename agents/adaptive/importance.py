"""Importance scorer: seed-averaged sigmoid of a 384-d MLP, then two frozen thresholds.

classify() gives 2 (high), 1 (mid) or 0 (low), as in importance/train/stage_e.py.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from .config import IMPORTANCE_MODEL_DIR, SEEDS
from .mlp import build_mlp


class ImportanceScorer:
    def __init__(self, model_dir: Path = IMPORTANCE_MODEL_DIR, seeds=SEEDS):
        model_dir = Path(model_dir)
        self.members = []
        for seed in seeds:
            ck = torch.load(model_dir / f"mlp_seed_{seed}.pt", weights_only=False, map_location="cpu")
            if int(ck["seed"]) != seed:
                raise ValueError(f"checkpoint seed mismatch for {seed}")
            model = build_mlp(ck["scaler_mean"].shape[0], list(ck["hidden"]), 1, float(ck["dropout"]))
            model.load_state_dict(ck["state_dict"])
            model.eval()
            self.members.append((model,
                                 np.asarray(ck["scaler_mean"], dtype=np.float64),
                                 np.asarray(ck["scaler_scale"], dtype=np.float64)))
        thr = json.loads((model_dir / "thresholds.json").read_text(encoding="utf-8"))
        self.t_low = float(thr["t_low"])
        self.t_high = float(thr["t_high"])

    def scores(self, emb32: np.ndarray) -> np.ndarray:
        """emb32: (n, 384) float32 embeddings. Returns (n,) mean sigmoid over seeds."""
        probs = []
        for model, mean, scale in self.members:
            x = torch.tensor((np.asarray(emb32, dtype=np.float64) - mean) / scale, dtype=torch.float32)
            with torch.no_grad():
                probs.append(torch.sigmoid(model(x).squeeze(1)).numpy().astype(np.float64))
        return np.mean(probs, axis=0)

    def classify(self, score) -> np.ndarray:
        return classify(score, self.t_low, self.t_high)


def classify(score, t_low: float, t_high: float) -> np.ndarray:
    score = np.asarray(score)
    return np.where(score >= t_high, 2, np.where(score >= t_low, 1, 0))
