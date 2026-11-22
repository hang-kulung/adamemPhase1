# AdaMem custom benchmark

The main set is 50 source sessions expanded into 646 independent task episodes. Each task gets a fresh strategy state, ingests the conversation through its `evaluation_turn`, and then receives the task question. The five files in `data/pilot_sessions/` are separate from the main aggregate.

Static tool outputs are ingested as conversation text. Referenced artifacts are added at their first reference. No live tools or APIs are called.

## Run the mock pilot

```bash
python scripts/run_adamem.py --mock --output-root experiments_adamem_mock_run01
```

The development config selects `subset: pilot`. It writes raw artifacts, comparisons, model-free label datasets, and analysis under the chosen output roots. The runner refuses to overwrite existing result roots; use a fresh `--output-root` for another run.

## Run the full main set

```bash
python scripts/run_adamem.py --config configs/phase1_adamem_main.yaml
```

This executes 646 tasks for each configured strategy. The main config uses Qwen2.5-1.5B on CPU; change the config copy before a real run if a different model or device is intended.

## Scoring and memory metrics

`judge_correct` drives task success and comparisons. Deterministic normalized matching against `expected_answer_short` (or the full answer when absent) and the judge's 0–1 score are retained as diagnostics. The configured Qwen model is also the judge.

RAG and Episodic retrieval results map stored source turns to graph-memory IDs using each node's `introduced_turn`. When a turn maps to several graph nodes, all are included in the mapping. MEM1 has one consolidated `<IS>` state; its retrieved graph IDs are estimated by token recall against each available node's content at a 0.7 threshold. Reports identify this as a state-content proxy.

Run the analyzer independently on saved artifacts with:

```bash
python scripts/analyze_adamem.py experiments_adamem_dev_mock
```
