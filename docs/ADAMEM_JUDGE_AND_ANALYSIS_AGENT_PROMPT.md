# Agent prompt: AdaMem benchmark judge pipeline (Selene, 0 to 5 scores), stale-memory check, and judged analysis

Paste everything below into the VS Code agent with the AdaMem Phase 1 repo open.
Tags: **[user]** my decision · **[observed]** seen in a real sample folder · **[spec]** what to build · **[repo]** my belief about the code, so verify · **[UNKNOWN → Phase 0]**.

---

You are working in the AdaMem Phase 1 repository. **The repository is the source of truth**; anything tagged [repo] is a belief to check. Read `CLAUDE.md` and `docs/ADAMEM_PHASE1_PROJECT_HANDOFF.md` first if they exist.

## Goal
The LoCoMo judge pipeline is finished (judge module, `scripts/judge_locomo.py`, judged analysis, Selene-1-Mini-Llama-3.1-8B, 0 to 5 scores). Build the **same evaluation process for the custom AdaMem benchmark**, for **RAG, Episodic and (later) MEM1**, computed **offline from saved run folders**, with no rerun of the memory agents:
1. an AdaMem judge (`evaluator/adamem_judge.py` + `scripts/judge_adamem.py`) using the **same judge model, scoring scale, parsing, caching, sharding, blindness and calibration logic** as the LoCoMo judge, with a prompt adapted to AdaMem's categories;
2. a deterministic **stale-memory check** (`evaluator/adamem_stale_check.py`), the AdaMem counterpart of LoCoMo's `date_resolved`;
3. a judged analysis script (`scripts/analyze_adamem_judged.py`).

## Decisions [user]
- **Same judge as LoCoMo:** `AtlaAI/Selene-1-Mini-Llama-3.1-8B`, 4-bit (NF4, fp16 compute), temperature 0, **integer scores 0 to 5**, two calls per item (answer correctness; context support), the same derived-class cut-offs as LoCoMo (≥ 4 / 2 to 3 / 0 to 1; copy the values from the LoCoMo cut-off file unless I approve a change).
- The judge runs on GPU (Kaggle T4s); the analysis runs on CPU from the judge output files.
- The LoCoMo implementation must keep working unchanged.

## Rules
1. **Phase 0 is read-only.** After each phase stop, report (format at the end) and wait for my OK.
2. **Ask before** any architectural change, in particular **before moving shared code out of `evaluator/locomo_judge.py` into a common module** (preferred approach: import the reusable functions from it; if that is not clean, propose a refactor and wait), before changing signatures of existing evaluators, before new dependencies, and **before any real-model run**. Unit tests and mock-judge runs are fine.
3. **Never write inside the run folders**, never edit `evaluation.json`/`metrics.json` or any existing result, config or dataset. The existing `judge` slot in `evaluation.json` (currently `deferred`) is **not** to be filled. All outputs go to a new directory outside the run root. Existing scoring (`adamem_hybrid_v1`) stays unchanged.
4. **Keep MEM1 in every table, script and test**; print "n/a: no run" where there is no MEM1 run yet.
5. The judge must be **blind** (see 1.6): no strategy names, no path names, and **no memory ids that reveal the strategy** (`rag_…`, `epi_…`, `refl_…`) in any prompt.
6. **Do not implement:** the F1 tie margin, strengths-list significance gating, a shared short-answer prompt (postponed by me).
7. Prompts, constants, cut-offs and model identifiers live in versioned files; changing one means a new version name.

## Data layout [observed in my sample zip]
**Run root** (pilot sample; the full run has the same shape with `agents_full` in the name):
```
adamem__agents__20261201-212801/            (pilot: 25 tasks)   |   adamem__agents_full__20261201-212801/ (646 tasks, 50 sessions)
    adamem_task_manifest.json   sessions[]: session_id, source_session_id, task_id, evaluation_turn, ingest_turns
    agent_run_sessions.json     frozen list of session ids ("S001__T01", ...)
    run_info.json  logs/
    raw/adamem/<S###__T##>/<rag|episodic>/seed1337/
        config.json conversation.json evaluation.json retrieval.json writes.json timings.json
        metrics.json memory_state.json tool_replay.json status.json hidden_states/ checkpoints/ memory_dump/
```
- **One task = one session folder** (`S001__T01`): the source conversation `S001` is ingested up to the task's evaluation turn, then one query turn (`Q_T01`) is asked. Tasks of the same source session share the conversation, so they are **correlated**: cluster statistics by `source_session_id` (and report by `domain`/`scenario_template`).
- `run_info.json` in a run root may list only one strategy because two strategy runs wrote into the same directory; **discover strategies from the folders**, not from `run_info.json`. A session counts as complete for a strategy only if its `status.json` says `EVALUATED`.
- Accept as `--root` any of: the run root, its `raw/adamem` directory, or a single session folder. I store full runs under `full_benchmark_runs/`, for example `full_benchmark_runs/adamem__agents_full__20261201-212801/` [UNKNOWN → Phase 0: confirm the real paths].
- **Query turn (`conversation.json`, last element)**: `turn_id` (`Q_T01`), `observation` (question), `prompt`, `response` (for example `<output>Vegetarian</output>`), `expected_answer`, `category`, `turn_metadata` with `metric: adamem_hybrid`, `difficulty` (D1 to D4 seen), `memory_category` (`factual_recall`, `knowledge_update` seen; **others exist, for example `irrelevant_memory_rejection`**), `expected_answer_short` (acceptable short answers, may be null), `expected_reasoning` (judge context only, may be null), `content_format`, `required_memory_ids`, `distractor_memory_ids`, `evaluation_turn`, `evidence_turn_ids`, and `strategy_specific` (`parsed_output`, `format_ok`, `closed_tag`, `prompt_tokens`, `completion_tokens`).
- **Ingest turns:** observations like `[turn 3 | tool | tool search_flights] Found 3 ANA flights ...`, with `turn_metadata.speaker` ∈ user / assistant / tool, `references_memory_ids`, `source_memory_ids`, `references_artifact_ids`, `content_format`. These give the **memory id → turn id** mapping.
- **`config.json` → `session_metadata`** carries the **ground-truth memory graph**: `memory_nodes[]` with `memory_id`, `introduced_turn`, `memory_type`, `content` (for example `"Priya's dietary requirement = vegetarian"`), `status` (`active` / `obsolete`), `updated_turn`, `updates_memory_id`, `dependent_tasks`, `status_at_evaluation`; plus `domain`, `scenario_template`, `difficulty`, `memory_category`, `required_memory_ids`, `distractor_memory_ids`.
- `evaluation.json` → `turn_evals[0]`: `details` (`scoring_version: adamem_hybrid_v1`, `extracted_answer`, `deterministic_correct`, `deterministic_normalized_candidates`, `judge_*` fields all `deferred`), a `judge` block holding the **existing judge prompt text** (0 to 1 score, with the rule: for `irrelevant_memory_rejection` mark correct only if the answer says the information was unavailable or unspecified; plausible unsupported guesses are incorrect) and `retrieval` (`precision`, `recall`, `mrr`).
- `retrieval.json`: `retrieved_items[]` with `memory_id`, `rank`, `content`, `source_turn_ids`; Episodic items also have `is_reflection` and component scores.
- `tool_replay.json` may list recorded tool calls (empty in my sample). Config shows `evaluation.judge_model: deferred` and `deterministic_normalization: case_whitespace_punctuation_articles`.

**Two sample cases (observed), to use as fixtures:**
- `S001__T01` (factual_recall, D1): question "What's Priya's current dietary requirement?", gold "Pescatarian — no red meat, but fish is fine." RAG answered "Vegetarian" (an **outdated** value: M002 is `obsolete`, updated at turn 15, although the updating turn was retrieved: recall 1.0). Episodic answered "Not strictly vegetarian, pescatarian" (semantically correct; the deterministic exact match says false).
- `S001__T02` (knowledge_update, D4): "Which airline should I actually book...?", gold "JAL — the preference was switched from ANA to JAL because ANA had no availability for the travel dates." Both strategies answered "ANA" (stale; the obsolete memory M001 was retrieved, and the update turn was retrieved too).

## What differs from LoCoMo (design deltas)
| Topic | LoCoMo pipeline | AdaMem pipeline |
|---|---|---|
| Unit | one session, many questions | one task per session folder; cluster by `source_session_id` |
| Gold | `expected_answer` | `expected_answer`, optional `expected_answer_short`, optional `expected_reasoning` |
| Categories | temporal / single-hop / ... | `memory_category` (factual_recall, knowledge_update, irrelevant_memory_rejection, ...) and `difficulty` D1 to D4 |
| Abstention | abstained answers skip call 1 and score 0 | **Must NOT skip**: for rejection tasks, abstaining is the correct answer. Skip call 1 only for an empty or missing extracted answer. |
| Date diagnostic | `date_resolved` | **stale-memory check** from `memory_nodes` (obsolete vs current) |
| Call 1 extra flag | `fully_resolved` | `uses_outdated_fact` |
| Call 2 | all questions | **skipped for rejection categories** (the answer is "not available", so "evidence present" is undefined); record id-level distractor retrieval instead |
| Excerpt ids in prompts | (check) | **neutral ids `E1..En`** mapped back after the call |
| Existing scorer | `v2_strict` | `adamem_hybrid_v1` (deterministic exact match, judge deferred) |

## 1. The judge (step 1) [spec]

### 1.1 Items
One item = one query turn of one run (each AdaMem session folder has exactly one). `collect_items(root, strategies)` builds `item_id = adamem|<session_id>|<strategy>|<seed>|<turn_id>` with: `question`, `gold` (`expected_answer`), `gold_short` (list or empty), `expected_reasoning`, `extracted_answer` (from `evaluation.json` details; fallback `strategy_specific.parsed_output`, then tag parse of `response`), `memory_category`, `difficulty`, `domain`, `scenario_template`, `source_session_id`, `session_id`, `seed`, `turn_id`, `required_memory_ids`, `distractor_memory_ids`, `evidence_turn_ids`, the **obsolete facts** (contents of `memory_nodes` with status `obsolete` at evaluation; shown to the judge as "outdated information"), and the **context** from the same strategy adapters as LoCoMo (RAG and Episodic: `retrieved_items` by rank; MEM1: the `<IS>` state the query saw; reuse the LoCoMo adapters, only adapting the id conventions).
Only items with an empty or missing extracted answer skip call 1 (`answer_score = 0`, `skip_reason = no_answer`).

### 1.2 Call 1: answer correctness (0 to 5)
Input: question, category, difficulty, gold, acceptable short answers (if any), expected reasoning (if any; "judge context only"), the answer, and the list of **outdated facts**. Output JSON:
```json
{"score": 0-5, "uses_outdated_fact": true|false, "reason": "one sentence"}
```
Use the **same 0 to 5 anchors as LoCoMo** (5 all key facts and nothing contradicting; 4 core correct with a minor gap; 3 mostly correct but one important element missing or vaguer than the gold; 2 some correct, relevant information but main answer incomplete or partly wrong; 1 mostly wrong with a trace of relevant information; 0 wrong, contradicting or unrelated), the same general rules (meaning not wording; extra correct detail fine; do not reward length; no outside knowledge), and add these **category rules** (file `evaluator/judge_prompts/adamem_answer_v1.md`, derived from the existing AdaMem judge prompt's rules plus the LoCoMo rubric):
- **factual_recall / current-context / extraction:** the key fact must match; acceptable short answers count as full credit.
- **knowledge_update:** the answer must give the **current** value. Stating an outdated value as current scores 0 or 1 and sets `uses_outdated_fact = true`. Giving both values and clearly saying which is current scores 5; listing both without choosing scores 2.
- **irrelevant_memory_rejection (abstention):** score 5 only if the answer says the information is unavailable or unspecified and does not guess; a hedged answer that still guesses scores 2 to 3; a plausible unsupported guess scores 0 or 1 (also if it uses a distractor memory).
- **tool-output / structured-content recall:** numbers, ids, names and units must match exactly; a wrong digit is score ≤ 2.
- **multi-step or reasoning tasks:** score the final conclusion against the gold; use `expected_reasoning` only as context for what a correct chain looks like, never as something the answer must repeat.
- Do **not** use the existing 0-to-1 judge prompt text from `evaluation.json` directly; reuse its rules in the new rubric. (Do not touch the stored prompt.)
Few-shot examples (`adamem_fewshot_v1.json`) are **synthetic** (not from the AdaMem data): one factual recall, one knowledge update giving the outdated value, one correct rejection, one guess on a rejection task, one partially correct answer; cover several score levels.

### 1.3 Call 2: context support (0 to 5)
Run for categories where the gold is a fact. Input: question, gold (and acceptable short answers), context excerpts with **neutral ids** `E1..En`. Output JSON:
```json
{"score": 0-5, "supporting_ids": ["E1"], "reason": "one sentence"}
```
Anchors as in LoCoMo (5 all needed information stated; 4 present with a small inference; 3 most present; 2 some; 1 tangential; 0 nothing). For **knowledge_update**, the context counts as supporting only if it contains the **current** value (an obsolete value alone scores ≤ 1). Same context budget (3,000 tokens by default), drop lowest-ranked items first, record `ctx_truncated`. **Rejection categories skip call 2** (`ctx_score = null`, `skip_reason = rejection_category`).

### 1.4 Shared mechanics (same as LoCoMo, reuse by import)
Strict JSON parse with one retry, integer 0 to 5 validation (non-integer or out of range = parse failure = missing, never 0), `max_new_tokens` 160 / 128, greedy, cache key = sha256(model id + revision hash + prompt, few-shot and cut-off file hashes + call type + canonical inputs), append-only JSONL cache, resume, `--shard i/n`, batching sorted by length, `--limit`, `--dry-run`, `--mock`. Derived classes from the cut-off file: `answer_class` correct (≥4) / partial (2 to 3) / incorrect (0 to 1); `ctx_class` answerable / partial / not_answerable.

### 1.5 Calibration helper
Same as LoCoMo: `--export-calibration N` writes a blind, stratified CSV (memory_category × strategy × judge score band, default 100; I label 0 to 5), `--score-calibration labeled.csv` reports exact and within-one agreement, quadratic-weighted kappa, Spearman, a 6×6 confusion matrix, agreement on derived classes, and the largest disagreements, versus the judge and versus the deterministic scorer. Because AdaMem has several categories, ensure each category is represented (including rejection and knowledge_update).

### 1.6 Blindness (important)
No strategy names or file paths in prompts, **and context excerpts use neutral ids `E1..En`**, because raw ids (`rag_S001_T0017`, `epi_…`, `refl_…`) reveal the strategy and, for Episodic, the reflection flag. The mapping back to the real memory ids is stored in the output. **Phase 0 must also check whether the existing LoCoMo judge showed the raw ids in its call-2 prompts**; if it did, tell me, because that weakens the LoCoMo blindness claim (do not change LoCoMo without my approval).

### 1.7 Output (new directory, outside the run root)
`full_benchmark_runs/_judge_outputs/adamem_judge_<judge_tag>_<prompt_version>/` containing `items.jsonl` (item fields, `answer_score`, `answer_class`, `uses_outdated_fact`, `answer_reason`, `skip_reason`, `ctx_score`, `ctx_class`, `ctx_supporting_ids` (real ids), `ctx_excerpt_map`, `ctx_reason`, `ctx_truncated`, `parse_status` per call, raw outputs, latency, `cache_hit`), `run_info.json` (judge model, revision hash, quantization, prompt/few-shot/cut-off hashes, command, counts, skip counts by reason, score histograms, timings, GPU), `cache.jsonl`. The run folders stay untouched (tested).

### 1.8 CLI
```
python scripts/judge_adamem.py \
    --root full_benchmark_runs/adamem__agents_full__20261201-212801 [--root <pilot root> ...] \
    --strategies rag episodic [mem1] --out full_benchmark_runs/_judge_outputs \
    --model AtlaAI/Selene-1-Mini-Llama-3.1-8B --quant 4bit --batch-size 8 \
    [--shard 0/2] [--limit N] [--dry-run] [--mock] \
    [--export-calibration 100 | --score-calibration labeled.csv]
```

## 2. Stale-memory check (step 2) [spec]
`evaluator/adamem_stale_check.py`: pure, deterministic, no model.
- Input: `extracted_answer`, the session's `memory_nodes`, `required_memory_ids`, `distractor_memory_ids`, gold. Parse memory contents of the form `key = value` (the value is the answer-bearing part; otherwise use the whole content).
- Output: `matches_current` (answer contains the current/required value after normalization), `matches_obsolete` (it contains an obsolete value that is not also part of the current value), `status` ∈ `current | obsolete | both | neither | not_applicable` (not applicable for categories without an update), plus the matched memory ids.
- Normalization: case, whitespace, punctuation, articles (reuse the benchmark's existing deterministic normalizer in `evaluator/adamem_metrics.py`); numbers compared exactly.
- Never guess: a partial or ambiguous overlap is `neither`.
- It is a **diagnostic cross-check next to the judge** (reported against `uses_outdated_fact` and the judge score), not a replacement.
- Also provide **id-level retrieval diagnostics** (deterministic): required-memory turns retrieved, distractor/obsolete-memory turns retrieved, and `stale_in_context` (an obsolete fact retrieved without its updating turn, versus with it), using the memory id → turn id mapping from the ingest turns' `references_memory_ids`/`source_memory_ids`. For Episodic, also whether coverage is only via a reflection's `source_turn_ids`.
Tests (fixtures from the two sample sessions above): "Vegetarian" → `obsolete`; "Not strictly vegetarian, pescatarian" → `current` (contains the current value); "ANA" for the airline update → `obsolete`; "JAL" → `current`; a rejection task answer "No information available" → `not_applicable`; an answer containing both → `both`.

## 3. Judged analysis (step 3) [spec]
`scripts/analyze_adamem_judged.py --root <run_root> [--root ...] --judge-dir <dir> [--strategies ...] [--out <dir>]` (CPU only; new output files `analysis_adamem_judged.txt/.json`, `questions_merged.csv`); it does not modify `scripts/analyze_adamem.py`.
**Scope control:** comparisons use only tasks complete (`EVALUATED`) for **every** compared strategy, list excluded tasks; print the Episodic importance rule from `config.json` and warn on mixed rules; print pilot vs full clearly (the pilot has 5 source sessions, so any interval is nearly meaningless; say so).
**Sections** (same structure as the LoCoMo judged analysis, adapted):
A. Coverage and validity: tasks and sessions per strategy, excluded tasks, judge model/revision, parse failures, skip counts by reason, format_ok.
B. Correctness: headline = **mean judge score (0 to 5)**, rate of score ≥ 4, threshold sensitivity (≥ 3, ≥ 4, = 5), score distribution per strategy, by `memory_category`, by `difficulty`, by `domain`/`scenario_template`; deterministic `adamem_hybrid_v1` exact-match alongside, with a judge-vs-deterministic cross-table and Spearman; Wilson CIs for rates and a **cluster bootstrap by `source_session_id`** (fixed seed) for means and rates.
C. Paired comparison: mean paired score difference with cluster-bootstrap CI and Wilcoxon signed-rank; binary (≥ 4) both / only A / only B / neither with exact sign test.
D. Retrieval and evidence: id-level recall, precision, MRR (existing), required-memory recall, **distractor and obsolete retrieval rates, `stale_in_context`**, Episodic direct / via-reflection / content-level split, mean `ctx_score` and `ctx_class` rates for fact categories, mean answer score by `ctx_class`, `ctx_supporting_ids` versus the required evidence.
E. Failure taxonomy per task: the LoCoMo classes (`correct_with_evidence`, `correct_without_evidence`, `evidence_present_wrong`, `evidence_present_abstained`, `evidence_missing_abstained`, `evidence_missing_wrong`, `format_failure`) **plus AdaMem-specific classes**: `stale_memory_use` (answer uses the outdated fact; judge flag or stale check), `correct_rejection`, `false_rejection` (abstains on a fact task), `rejection_failure` (guesses on a rejection task). Partial answers stay a separate column.
F. Efficiency from `timings.json`, `writes.json`, `strategy_specific`: ingest time per turn (median, 95th percentile; Episodic reflection turns separately), retrieval and generation latency, prompt and completion tokens, memory size, LLM calls per task; also **ingest cost versus conversation length** (tasks re-ingest their conversation prefix, so cost grows with `ingest_turns`); same GPU caveat (RAG and Episodic ran in parallel on different GPUs).
G. Strategy-specific: Episodic importance mean and standard deviation, importance-vs-required-evidence ranking (AUC), reflection share; RAG rank/score of required evidence; MEM1 format_ok, state tokens, stray tool calls, and `ctx_score` on the `<IS>` state; "n/a: no run" otherwise.
H. Disagreement review: top N items where the judge and the deterministic score disagree, where the stale check and the judge disagree, and all high-difficulty knowledge_update cases with `stale_memory_use`.
Every table shows n.

## 4. Phased plan

### Phase 0: inspect (read-only)
Read the **finished LoCoMo implementation** (`evaluator/locomo_judge.py`, `scripts/judge_locomo.py`, `evaluator/judge_prompts/`, the cut-off config, `scripts/analyze_locomo_judged.py`, `docs/LOCOMO_JUDGED_ANALYSIS.md` and its judge output folders) and report: what is reusable by import, what is LoCoMo-specific, the real Selene behaviour you observed (score histogram, parse failures, whether 0 and 1 were used, calibration result if any), any prompt-format adaptation you had to make to Selene, and whether excerpt ids were neutral. Read `benchmarks/adamem.py`, `evaluator/adamem_metrics.py` (including the existing judge prompt builder and normalizer), `scripts/analyze_adamem.py`, `scripts/run_adamem.py`, and the benchmark data schema (memory categories, difficulty levels, memory_nodes, artifacts, content formats). Inspect the AdaMem pilot and full run folders read-only: layout, number of tasks per strategy and how many are `EVALUATED`, the **list of all `memory_category` values and difficulties actually present**, how tool outputs and artifacts appear in observations, and whether any `tool_replay.json` is non-empty. Run existing tests.
Report discrepancies with my [observed] notes, the unknowns, and questions for me (for example: which categories exist, whether acceptable short answers are lists, whether rejection categories need a different call-2 rule). Stop.

### Phase 1: judge module (no real model)
`evaluator/adamem_judge.py` (importing shared LoCoMo-judge functions), `evaluator/judge_prompts/adamem_answer_v1.md`, `adamem_context_v1.md`, `adamem_fewshot_v1.json`, `configs/adamem_judge_cutoffs_v1.yaml` (values copied from the LoCoMo cut-offs), item collection and adapters. Tests (`tests/test_adamem_judge.py`): item collection on the real-shaped fixtures (the two sample sessions) with all three root forms; the abstain item is **not** skipped; empty answer is skipped; rejection categories skip call 2; prompts contain no strategy names, paths or raw memory ids (`E1..En` only) and map back correctly; outdated facts are included; parser edge cases as in LoCoMo; resume, shards, cache keys; derived classes; run folders unchanged after a mock run.
**Acceptance:** all tests pass, LoCoMo tests still pass, no existing file changed (or a refactor proposed and approved first).

### Phase 2: stale-memory check and retrieval diagnostics
`evaluator/adamem_stale_check.py` and `tests/test_adamem_stale_check.py` with the cases above. **Acceptance:** tests pass; no existing file changed.

### Phase 3: judge script
`scripts/judge_adamem.py` with `--mock`, `--dry-run`, `--limit`, shards, calibration export and scoring. Run `--dry-run` on the **pilot** and on the **full** run roots: item counts per strategy and category, how many items skip call 2, prompt token statistics, and the number of calls. **Acceptance:** mock run on the sample session folders produces the output files; tests pass.

### Phase 4: judged analysis
`scripts/analyze_adamem_judged.py` per section 3, tested on a synthetic multi-session run with a mock judge, on the real sample folders, and with a MEM1 fixture. **Acceptance:** all sections print, with "n/a: no run" where needed; statistics functions have fixed-seed tests.

### Phase 5: real run (only after my approval)
1. **Pilot first:** run the real judge on the 25-task pilot (about 100 calls), report the score histogram and a few examples including the two sample cases, and **wait for my OK**. Then report an estimate for the full run from the measured latency of the LoCoMo judge run (my expectation: about 2,500 calls for 646 tasks × 2 strategies, fewer than LoCoMo because rejection tasks skip call 2).
2. Run the full set on Kaggle (sharded across the two T4s), merge, then I label the calibration sample (0 to 5) and you run `--score-calibration`.
3. Run the analysis and write `docs/ADAMEM_JUDGED_ANALYSIS.md` with the tables, sample sizes, judge model and revision, calibration result and limits. Do not choose conclusions to favour any strategy. Note whether Episodic's full run was complete when judged.

## 5. Definition of done
- Tests for the AdaMem judge, stale check and analysis pass together with all existing tests (including LoCoMo); run folders and existing results untouched.
- Same judge model, scale, mechanics, cut-offs and blindness as LoCoMo, with AdaMem-specific rubric, stale-memory handling and rejection-category rules.
- MEM1 supported by the adapters and analysis paths and tested on a fixture.
- After approval: judge output for the pilot and the complete full-run tasks, calibration agreement, and the judged analysis report in new folders.

## 6. Known risks
- Selene may not reliably judge knowledge-update and rejection rules; calibration must cover those categories, and stale-check disagreements are reviewed manually.
- Rejection tasks: abstention is correct there, so reuse of LoCoMo's abstain-skip would silently zero them; the tests guard it.
- The pilot has 5 source sessions; the full set has 50. Confidence intervals must be clustered and the pilot treated as a smoke test.
- Tasks of the same source session are correlated and re-ingest overlapping conversation prefixes.
- The full Episodic run was still being completed when I last heard (369 of 646 at that time); analyze only tasks complete for all compared strategies.
- Episodic used `heuristic_v1` importance; the analysis prints the rule.

## 7. Report format after every phase
1. Files read, created, changed. 2. Commands run and trimmed output. 3. Tests pass/fail. 4. Discrepancies between this prompt and the repo. 5. Decisions needed from me. 6. Proposed next phase.
