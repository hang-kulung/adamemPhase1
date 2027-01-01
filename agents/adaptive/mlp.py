"""MLP definitions and seed ensembles shared by the gates (inference only)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch import nn

from .config import SEEDS


def build_mlp(n_in: int, hidden: list[int], n_out: int, dropout: float = 0.0) -> nn.Sequential:
    """Linear -> ReLU -> Dropout blocks, then a linear output. Same layout as training."""
    layers, prev = [], n_in
    for h in hidden:
        layers += [nn.Linear(prev, h), nn.ReLU(), nn.Dropout(dropout)]
        prev = h
    layers.append(nn.Linear(prev, n_out))
    return nn.Sequential(*layers)


def architecture(state_dict: dict) -> tuple[int, list[int], int]:
    """(n_in, hidden, n_out) read from the Linear weights of a state dict."""
    idx = sorted(int(k.split(".")[0]) for k in state_dict if k.endswith(".weight"))
    shapes = [tuple(state_dict[f"{i}.weight"].shape) for i in idx]
    return shapes[0][1], [s[0] for s in shapes[:-1]], shapes[-1][0]


def load_state_model(state_dict: dict) -> nn.Module:
    n_in, hidden, n_out = architecture(state_dict)
    model = build_mlp(n_in, hidden, n_out)
    model.load_state_dict(state_dict)
    model.eval()
    return model


def load_seed_models(model_dir: Path, pattern: str, seeds=SEEDS) -> list[nn.Module]:
    """Load the raw state dicts `pattern.format(seed=...)` (Read and Write checkpoints)."""
    models = []
    for seed in seeds:
        sd = torch.load(Path(model_dir) / pattern.format(seed=seed), weights_only=True,
                        map_location="cpu")
        models.append(load_state_model(sd))
    return models


def mean_softmax(models: list[nn.Module], x: torch.Tensor) -> np.ndarray:
    """Mean over seeds of the softmax over the output units, in float64."""
    with torch.no_grad():
        return np.mean([torch.softmax(m(x).double(), dim=1).numpy() for m in models], axis=0)
