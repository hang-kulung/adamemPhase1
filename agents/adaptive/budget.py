"""Exact Qwen2.5-7B token counting and per-store budget packing (Stage 2).

Only the tokenizer file is read (tokenizer.json). No model weights are loaded.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Callable, Mapping, Sequence


class QwenTokenCounter:
    """Exact token counts with the Qwen2.5-7B tokenizer (no special tokens added)."""

    def __init__(self, tokenizer_json: Path | str):
        from tokenizers import Tokenizer

        path = Path(tokenizer_json)
        if not path.is_file():
            raise FileNotFoundError(
                f"Qwen2.5-7B tokenizer.json not found at {path}. Stop and ask before "
                "downloading anything; token counts are never estimated.")
        self.path = path
        self._tok = Tokenizer.from_file(str(path))

    def count(self, text: str) -> int:
        return len(self._tok.encode(text, add_special_tokens=False).ids)


def allocate(weights: Mapping[str, float], total: int) -> dict[str, int]:
    """Per-store budget = floor(total * weight). The weights sum to 1, so the budgets sum to <= total."""
    budgets = {k: int(math.floor(total * float(w) + 1e-9)) for k, w in weights.items()}
    if sum(budgets.values()) > total:
        raise ValueError(f"budgets {budgets} exceed total {total}")
    return budgets


def pack_lines(lines: Sequence[str], budget: int,
               count: Callable[[str], int]) -> tuple[list[str], int, int]:
    """Keep lines in order. Stop at the first line that does not fit; that line and every
    later line are dropped. Returns (kept, tokens_used, lines_dropped)."""
    kept: list[str] = []
    used = 0
    for i, line in enumerate(lines):
        n = count(line)
        if used + n > budget:
            return kept, used, len(lines) - i
        kept.append(line)
        used += n
    return kept, used, 0
