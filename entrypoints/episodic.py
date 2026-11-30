"""Entry point: Episodic agent on the plain base Qwen2.5-7B.

    python -m entrypoints.episodic --check-model     # is the right model loaded on Colab?
    python -m entrypoints.episodic --switch-model    # run the demo session, switching model if needed
    python -m entrypoints.episodic --session-file my_session.json

    from entrypoints import episodic
    episodic.run(sessions=[...], switch_model=True)
See entrypoints/common.py for all options.
"""
from __future__ import annotations

import sys
from pathlib import Path

if __package__ in (None, ""):   # allow "python entrypoints/episodic.py" as well as "-m"
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from entrypoints.common import check_model, cli, run_agent  # noqa: E402

STRATEGY = "episodic"


def run(**kwargs):
    return run_agent(STRATEGY, **kwargs)


def check(**kwargs):
    return check_model(STRATEGY, **kwargs)


if __name__ == "__main__":
    raise SystemExit(cli(STRATEGY))
