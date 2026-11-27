# AMA-Bench Phase 5: analysis and label audit

## Analysis wrapper

Added [`scripts/analyze_ama.py`](../scripts/analyze_ama.py), an AMA-specific wrapper that reads saved artifacts only and writes `analysis_ama.json`, `analysis_ama.txt`, and `analysis_ama_questions.csv` under the experiment root. It reports all three strategies by headline proxy success/F1/abstention, AMA type A–D, domain, approximate evidence availability, failure category, and paired exact sign test. It includes the official AMA capability names and the proposed tool-use competency names.

Evidence availability is an approximation: normalized gold-token recall of at least 0.70 in returned retrieval context. For MEM1, that context is the `<IS>` state included in its query retrieval record. AMA supplies no gold evidence turn IDs, so the report does not treat this proxy as annotated evidence or real retrieval recall. No evidence-annotated flag was added.

## Mock output interpretation

Run command:

```bash
python scripts/analyze_ama.py experiments_ama_dev_mock --datasets datasets_ama_dev_mock
```

This analyzes mock backend outputs, not model performance:

- 20 episodes and 240 questions per strategy; proxy success is 0.000 for all three. Mean token F1 is about 0.071 for RAG/Episodic and near zero for MEM1; abstention is 0.000.
- All three paired comparisons have 240 neither-correct outcomes and sign-test `p=1.0`.
- Approximate gold-text availability is RAG 7.9%, Episodic 4.6%, MEM1 0%. This is only the token-recall proxy described above.
- The output is in [`experiments_ama_dev_mock/analysis_ama.txt`](../experiments_ama_dev_mock/analysis_ama.txt), with machine-readable JSON and per-question CSV alongside it.

## Label degeneracies observed

Existing labelers ran during Phase 4; this phase inspected those outputs and did not change label semantics. `analysis_ama.txt` lists all constant columns it found. The main implications are:

- **Evidence labels cannot represent AMA annotations.** The benchmark has no gold evidence turn IDs. `is_gold_evidence` is always false, `num_questions_depending` is zero, and `label_evidence_v1` is always `3.0`. `evidence_used_correctly` is also false throughout this mock sample. The requested evidence-annotated flag remains unimplemented pending approval.
- **No read-MPL training examples were produced.** All 240 query comparisons are ties, so the labeler wrote `ties.csv` and omitted `train.csv`; all 20 session labels are `tie`.
- **Mock outcomes collapse write/importance labels.** Used write examples are all `RETRIEVED_BUT_ANSWER_WRONG`; importance labels are only 3.0 or 5.0, with no 8.0 “used correctly” tier.
- **Task-type features are constant by benchmark design.** Every session has AdaMem `task_type=tool_use`, so `task_type_factual=0`, `task_type_planning=0`, and `task_type_tool_use=1` throughout. This feature remains potentially useful in a cross-benchmark dataset.
- Several placeholder features are constant or blank in these CSV partitions. Those should not be interpreted as measured zero behavior.

## LoCoMo regression comparison

No stored LoCoMo analysis output existed in the workspace before this phase. I ran a separate one-window LoCoMo mock in `/tmp/ama_phase5_locomo_exp_mock`, saved its three analysis outputs as a temporary baseline, reran the unchanged `scripts/analyze_locomo.py`, and diffed the results. `analysis_locomo.txt`, `analysis_locomo.json`, and `analysis_questions.csv` were byte-identical. No LoCoMo analysis/scoring code or labeler was changed.

## Validation

- AMA analysis command completed and produced the three analysis artifacts.
- Label CSV inspection covered read, write, and importance outputs; 55 constant-column/empty-training findings are recorded in the JSON and text report.
- LoCoMo mock analysis repeat diff: all three outputs identical.
- This analysis reads saved mock responses only; no model or judge was run.

## Phase 5 gate

AMA analysis and label-degeneracy reporting are complete. Phase 6 starts with a mock validation already completed in Phase 4; any real-model cost run still requires explicit approval before execution.
