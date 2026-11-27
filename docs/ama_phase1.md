# AMA-Bench Phase 1: loader

## Implementation

Added [`benchmarks/ama_bench.py`](../benchmarks/ama_bench.py) with `load_ama(...)` and `write_ama_manifest(...)`. It loads the JSONL, filters domains and question types, enforces a strict `< max_total_tokens` limit using the cached Qwen2.5-0.5B tokenizer, samples deterministically with a per-domain round-robin allocation, and allows explicit session IDs to override the sample count. It records the source SHA-256 and selection metadata in each session and manifest.

Each source trajectory step becomes one `ingest` turn. Text uses the upstream `Step {turn_idx}: / Action: / Observation:` serialization. The task description is stored in session metadata and added as a header to the first ingest turn; action and observation values use the same string formatting as upstream. All selected QA pairs follow the ingest turns as `query` turns with their expected answer, AMA type, competency, UUID, domain, task type, and `ama_match` metric metadata. Empty evidence lists validate successfully in the existing schema.

No schema, runner, evaluator, agent, or finished benchmark code changed. Tool replay is not used because the recorded action/output sequence is plain ingest text.

## Selected pilot at seed 1337 and 32,768-token cap

| Domain | Episode | Ingest turns | Qwen tokens | Queries |
|---|---:|---:|---:|---:|
| TEXT2SQL | 91 | 27 | 8,915 | 12 |
| TEXT2SQL | 92 | 9 | 3,810 | 12 |
| TEXT2SQL | 98 | 27 | 1,650 | 12 |
| TEXT2SQL | 106 | 27 | 15,585 | 12 |
| TEXT2SQL | 108 | 27 | 9,709 | 12 |
| TEXT2SQL | 110 | 27 | 10,493 | 12 |
| TEXT2SQL | 121 | 26 | 16,862 | 12 |
| TEXT2SQL | 122 | 27 | 12,221 | 12 |
| TEXT2SQL | 125 | 14 | 7,877 | 12 |
| TEXT2SQL | 138 | 19 | 9,993 | 12 |
| WEB | 181 | 31 | 23,738 | 12 |
| WEB | 186 | 11 | 13,165 | 12 |
| WEB | 189 | 22 | 32,404 | 12 |
| WEB | 193 | 25 | 20,323 | 12 |
| WEB | 195 | 31 | 13,737 | 12 |
| WEB | 196 | 12 | 11,738 | 12 |
| WEB | 197 | 12 | 13,037 | 12 |
| WEB | 198 | 12 | 15,496 | 12 |
| WEB | 201 | 31 | 28,922 | 12 |
| WEB | 204 | 21 | 16,502 | 12 |

The table is the deterministic balanced sample emitted by the loader. Counts include the task header and each episode remains below 32,768 Qwen tokens; the closest selected episode is WEB 189 at 32,404 tokens. A tokenizer warning is emitted while scanning longer ineligible episodes, but tokenization does not truncate them and no model inference is performed.

## Dataset detail discovered during implementation

Some source `action` values are not strings. The upstream serializer interpolates values into an f-string, which converts them to text; the loader mirrors that behavior instead of rejecting or modifying source values. `num_turns` is checked against trajectory length. The tokenizer warns for very long rows during selection, but no model is run and no trajectory is truncated.

## Validation

- `python -m pytest tests/test_ama.py -q`: 3 passed, 1 skipped. The optional real-data test skipped because this Python environment does not have the Qwen tokenizer cached; no dependencies were installed.
- A direct run under the `adamem` environment, which has the cached tokenizer, loaded the 20-episode pilot and validated all sessions. It printed the table above. The runner/model was not invoked.
- The existing regression tests and isolated mock LoCoMo run were already run successfully in Phase 0; this phase does not modify any shared code.

## Phase 1 gate

Loader and manifest implementation is complete. Phase 2 would add the deterministic AMA proxy scorer and its evaluator dispatch. The headline success rule, judge hook, evidence-annotation flag, and analysis-script changes remain gated for their later planned phases.
