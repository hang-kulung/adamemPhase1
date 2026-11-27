# AMA-Bench Phase 4: config and mock runner

## Implementation

Added [`configs/phase1_ama_dev.yaml`](../configs/phase1_ama_dev.yaml) with the Phase 1 selection: TEXT2SQL + WEB, 32,768-token cap, 20 episodes, all four QA types, seed 1337, and RAG/Episodic/MEM1. Proxy scoring is selected and judge configuration is explicitly disabled. Outputs use AMA-specific experiment, dataset, and SQLite paths.

Added [`scripts/run_ama.py`](../scripts/run_ama.py) with `--config`, `--mock`, and `--num-episodes`. It writes a frozen episode manifest, runs all configured strategies through the existing phase runner, builds the SQLite index and three label datasets, prints per-episode success/F1, and refuses to overwrite any existing experiment, dataset, or database output path. Mock mode switches to the mock LLM and hash embedder, appends `_mock` to output paths, and forcibly disables judging.

## Mock run

Command:

```bash
/home/hang_kulung21/miniconda3/envs/adamem/bin/python scripts/run_ama.py --mock
```

The run selected 20 episodes (10 per domain), completed RAG, Episodic, and MEM1 for all episodes, and generated the read, write, and importance label datasets. Mock scores are not model results; all strategy comparisons tied as expected for the phase’s mock-backend smoke test.

Output roots:

- `experiments_ama_dev_mock/`
- `datasets_ama_dev_mock/`
- `db/experiments_ama_dev_mock.sqlite`

An artifact audit found 60 raw strategy runs; every run is `EVALUATED`, includes all expected raw files, has a non-empty `retrieval.json`, and has 12 evaluated query turns. Results and labels are isolated under the `_mock` paths. The non-mock configured paths were not created.

The loader requires the cached Qwen tokenizer to enforce the token cap, including in mock mode; it does not load model weights or run inference in mock mode. Tokenizing the longest candidate produced a Transformers warning about exceeding the tokenizer’s configured sequence length, but tokenizer encoding returned the full sequence and the episode was filtered by the configured cap.

## Validation

- `python scripts/run_ama.py --mock` under the `adamem` environment: completed successfully.
- Raw artifact audit: 60 runs, zero failed/missing-artifact cases.
- `py_compile` and YAML parsing completed as part of runner startup; the run itself parsed the config.
- No real LLM or embedding-model inference was run.

## Phase 4 gate

The AMA mock pipeline and artifacts are complete. Phase 5 is analysis and labels: add AMA-specific stratified reporting, evidence-availability and failure diagnostics, and document label degeneracies. No existing analysis scripts were generalized in this phase.
