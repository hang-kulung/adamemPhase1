# Resuming a MemoryAgentBench run

Run with `--resume` from the start if the process may be interrupted:

```bash
python scripts/run_mab.py --config configs/phase1_mab_dev.yaml --resume
```

After a kill or restart, rerun the same command with the same config. The
runner verifies that the saved context manifest and per-run config match,
reuses strategy runs already marked `EVALUATED`, and restores the latest
complete turn checkpoint for an interrupted strategy. If an older partial run
has no turn checkpoints, that one strategy restarts from its first turn.

Each completed turn checkpoint lives under
`<experiments_root>/raw/memoryagentbench/<session>/<strategy>/seed<seed>/checkpoints/<turn_id>/`.
It contains the memory state needed by RAG, Episodic, or MEM1 plus that turn's
artifacts. Aggregate JSON files are rebuilt from committed checkpoints when
resuming. The runner atomically replaces JSON files so a process kill during a
write leaves the previous complete file intact.

Use the exact same config and output paths when resuming. To start a distinct
run, make a separate config with new `experiments_root`, `datasets_root`, and
`db_path` values. Without `--resume`, the existing overwrite guard remains in
effect.

The Qwen wrapper also uses SDPA for long prompt attention where supported,
passes `logits_to_keep=1` on models that expose that option, and extracts the
final-layer response representation from the base transformer without keeping
all layer activations or computing vocabulary logits. The saved response
hidden-state representation remains mean-pooled over response tokens.
