#!/usr/bin/env python
"""Interactive inference with the Episodic agent (plain base Qwen2.5-7B on Colab).

1. You enter memories (one per line), or load them with --memories-file. Each one is stored
   exactly as the agent stores an ingest turn (episode epi_D1_<n>, importance rated by the model).
   When the ratings since the last reflection reach 75 the model writes one (refl_D1_<n>), and the
   script prints it.
2. You ask questions. The agent retrieves episodes and reflections (recency + relevance +
   importance), builds the prompt with its own code (Episodic system prompt, <user>,
   <memories>, prefilled <output>), and the model's reply is printed exactly as returned.

    python scripts/infer_episodic.py                  # interactive; needs the base model on Colab
    python scripts/infer_episodic.py --switch-model   # load the base model on Colab first if needed
    python scripts/infer_episodic.py --memories-file notes.txt --show-prompt
    python scripts/infer_episodic.py --mock           # no Colab; fake model + hash embeddings

While asking questions: "+ some text" stores another memory, quit (or Ctrl-D) exits.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from infer_rag import interactive  # noqa: E402

if __name__ == "__main__":
    interactive("episodic", __doc__)
