# AMA-Bench Phase 6: first real CPU smoke

## Run configuration and result

Ran Qwen2.5-0.5B-Instruct on CPU in float32 with RAG, Episodic, and MEM1 for the shortest eligible pilot episode, `ama_text2sql_128` (11 ingest turns, 12 questions, 665 Qwen tokens including task text). The frozen config is [`configs/phase1_ama_cpu_smoke.yaml`](../configs/phase1_ama_cpu_smoke.yaml); raw outputs, labels, and analysis are in [`experiments_ama_cpu_smoke`](../experiments_ama_cpu_smoke), [`datasets_ama_cpu_smoke`](../datasets_ama_cpu_smoke), and `db/experiments_ama_cpu_smoke.sqlite`.

The shell-measured end-to-end command time was **6m03.4s** (`user 15m54.3s`, `sys 3.7s`). All three strategy runs are `EVALUATED`, with 12 evaluated queries and all expected artifacts, including `retrieval.json`.

| Strategy | Runner-recorded total turn time | Mean ingest turn time | Ingest LLM generation time | Mean query turn time |
|---|---:|---:|---:|---:|
| RAG | 73.36 s | 0.31 s | 0.00 s | 5.83 s |
| Episodic | 110.51 s | 2.19 s | 23.80 s total | 7.20 s |
| MEM1 | 53.02 s | 3.42 s | 37.57 s total | 1.29 s |

Runner-recorded turn times sum to 236.89 s. The difference from shell wall time includes tokenizer/data selection, model and embedder initialization, Hub metadata retries, checkpoint/artifact writing, SQLite indexing, and label generation. Qwen and BGE weights were available in the local cache; the Hub was unreachable during optional metadata checks, but both models loaded and the run completed.

Ingest hidden states are cached once per session and shared across strategies. Since RAG runs first, its per-ingest timing includes Qwen hidden-state extraction; Episodic and MEM1 reuse those cached vectors. Treat the per-strategy ingest figures as observed runner timings, not isolated strategy cost estimates.

## Analysis

`python scripts/analyze_ama.py experiments_ama_cpu_smoke --datasets datasets_ama_cpu_smoke` completed. See [`analysis_ama.txt`](../experiments_ama_cpu_smoke/analysis_ama.txt) for the complete report.

- Proxy success was 0/12 for all three strategies. Mean token F1 was RAG 0.173, Episodic 0.163, MEM1 0.020; abstention rates were 0.167, 0.083, and 1.000 respectively.
- All paired success comparisons had 12 neither-correct questions and exact sign-test `p=1.0`.
- The proxy evidence-availability estimate was 0% for all strategies at the selected 0.70 normalized token-recall threshold.
- MEM1 abstained on all 12 questions because it failed to initialize usable memory in this run: `format_ok_rate` was 0, all 11 saved state snapshots were empty, and its write responses did not follow the required `<IS>...</IS>` format. This makes its question score a prompt/format compliance failure, not a test of how much information the bounded state can preserve.
- This selected SQL trajectory is dominated by tool failures: 8 of 9 calls at steps 2–9 returned the same HTTP 500 error. The run therefore mostly tests recall of a failed execution trace, not successful SQL task completion.

These are diagnostic proxy scores, not official AMA-Bench judge scores. Partial lexical overlap can miss semantically correct answers, while the evidence-availability measure is only a gold-token-recall heuristic and does not prove that the retrieved material lacks evidence. The episode contains only 4 A, 3 B, 3 C, and 2 D questions, so type-level rates are highly unstable. Episodic findings remain confounded by the known retrieval-score normalization issue. This smoke run is useful for measuring execution and checking artifacts, not for ranking the strategies.

## Next authorization gate

The first real run is complete. The next proposed scale check is Qwen2.5-1.5B on about five short episodes from one domain for RAG/Episodic, plus MEM1 on one or two episodes. The plan requires a separate approval before that real run; no 1.5B run has started.
