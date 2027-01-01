"""Stage 2 entry point: adaptive memory, mix mode, dev sessions only.

Mock LLM (plumbing only, no answer quality claims), real BGE embeddings, exact Qwen2.5-7B
token counts from tokenizer.json. Four configurations run as four strategies.

    python -m entrypoints.adaptive                        # all dev sessions
    python -m entrypoints.adaptive --limit-sessions 2     # first N dev sessions
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Optional, Sequence

if __package__ in (None, ""):   # allow "python entrypoints/adaptive.py" as well as "-m"
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

os.environ.setdefault("HF_HUB_OFFLINE", "1")

from agents.adaptive.agent import AdaptiveAgent  # noqa: E402
from agents.adaptive.components import build_components, load_settings  # noqa: E402
from agents.adaptive.config import REPO_ROOT, load_yaml  # noqa: E402
from agents.adaptive.dev_sessions import load_dev_sessions  # noqa: E402
from llm.qwen_wrapper import MockBackend  # noqa: E402
from runner.experiment_runner import run_phase1  # noqa: E402

DEFAULT_CONFIG = REPO_ROOT / "configs" / "adaptive" / "stage2_mix.yaml"


def run(config_path: Path = DEFAULT_CONFIG, *, limit_sessions: Optional[int] = None,
        output_dir: Optional[Path] = None, progress: bool = True) -> list[dict]:
    cfg = load_yaml(config_path)
    config_hash = hashlib.sha256(json.dumps(cfg, sort_keys=True, default=str).encode()).hexdigest()[:8]
    out = Path(output_dir) if output_dir else REPO_ROOT / cfg["output_root"] / f"stage2_{config_hash}"

    sessions = load_dev_sessions(cfg["data"], cfg["tasks"], cfg["benches"])
    if limit_sessions is not None:
        sessions = sessions[:limit_sessions]
    if not sessions:
        raise SystemExit("no dev sessions found")

    llm = MockBackend()
    llm.supports_hidden_states = False   # no hidden states in Stage 2
    parts = build_components(cfg)
    settings = load_settings(cfg)

    def builder(strategy: str) -> AdaptiveAgent:
        return AdaptiveAgent(parts, settings, llm, cfg["configurations"][strategy])

    run_config = {
        "experiment_id": f"stage2_mix_{config_hash}",
        "stage": cfg["stage"], "mode": cfg["mode"],
        "configurations": cfg["configurations"],
        "budget_tokens": cfg["budget_tokens"],
        "evaluation": {"judge_model": None},
        "llm": "mock", "embedder": cfg["embedding"]["model"],
        "tokenizer": "Qwen2.5-7B tokenizer.json",
    }
    return run_phase1(sessions, list(cfg["seeds"]), list(cfg["configurations"]), builder,
                      llm, out, run_config, config_hash, progress=progress)


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    ap.add_argument("--limit-sessions", type=int, default=None)
    ap.add_argument("--output-dir", type=Path, default=None)
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args(argv)
    comparisons = run(args.config, limit_sessions=args.limit_sessions,
                      output_dir=args.output_dir, progress=not args.quiet)
    print(f"sessions x seeds compared: {len(comparisons)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
