# Agent prompt: AMA-Bench judge pipeline (Selene, 0 to 5 scores), model-free diagnostics, and judged analysis

Paste everything below into the VS Code agent with the AdaMem Phase 1 repo open.
Tags: **[user]** my decision · **[observed]** seen in a real sample folder · **[spec]** what to build · **[repo]** my belief about the code, so verify · **[UNKNOWN → Phase 0]**.

---

You are working in the AdaMem Phase 1 repository. **The repository is the source of truth**; anything tagged [repo] is a belief to check. Read `CLAUDE.md` and `docs/ADAMEM_PHASE1_PROJECT_HANDOFF.md` first if they exist.

## Goal
The LoCoMo judge and the AdaMem judge pipelines are finished (judge modules, `scripts/judge_locomo.py`, `scripts/judge_adamem.py`, judged analyses; Selene-1-Mini-Llama-3.1-8B, 0 to 5 scores). Build the **same evaluation process for AMA-Bench** (`ama_bench`, `agents_full` variant), for **RAG, Episodic and (later) MEM1**, computed **offline from saved run folders**, with no rerun of the memory agents:
1. an AMA judge (`evaluator/ama_judge.py` + `scripts/judge_ama.py`) using the **same judge model, scale, parsing, caching, sharding, blindness and calibration logic** as the two finished judges, with prompts adapted to AMA's question types;
2. a deterministic, model-free **diagnostics module** (`evaluator/ama_diagnostics.py`), the AMA counterpart of LoCoMo's `date_resolved` and AdaMem's stale-memory check;
3. a judged analysis script (`scripts/analyze_ama_judged.py`).

## Decisions [user]
- **Same judge as before:** `AtlaAI/Selene-1-Mini-Llama-3.1-8B`, 4-bit (NF4, fp16 compute), temperature 0, **integer scores 0 to 5**, two calls per item (answer correctness; context support), the same derived-class cut-offs (≥ 4 / 2 to 3 / 0 to 1; copy from the existing cut-off files unless I approve a change).
- The judge runs on GPU (Kaggle T4s); the analysis runs on CPU from the judge output files.
- The LoCoMo and AdaMem implementations must keep working unchanged.

## Rules
1. **Phase 0 is read-only.** After each phase stop, report (format at the end) and wait for my OK.
2. **Ask before** any architectural change, in particular before moving shared code out of `evaluator/locomo_judge.py` / `evaluator/adamem_judge.py` into a common module (preferred: import the reusable functions; if not clean, propose a refactor and wait), before changing signatures of existing evaluators, before new dependencies, and **before any real-model run**. Unit tests and mock-judge runs are fine.
3. **Never write inside the run folders**, never edit `evaluation.json`/`metrics.json` or any existing result, config or dataset. The existing `judge` slot in `evaluation.json` (currently `null`) is **not** to be filled. All outputs go to a new directory outside the run root. Existing scoring (`ama_proxy_v1`) stays unchanged.
4. **Keep MEM1 in every table, script and test**; print "n/a: no run" where there is no MEM1 run yet.
5. The judge must be **blind**: no strategy names, no paths, and **no memory ids that reveal the strategy** (`rag_…`, `epi_…`, `refl_…`) in any prompt. Excerpts use neutral ids `E1..En`.
6. **Do not implement:** the F1 tie margin, strengths-list significance gating, a shared short-answer prompt (postponed by me). The AMA agent prompt already contains a benchmark rule ("answer directly and concisely, but include every key fact…"); do not touch it.
7. Prompts, constants, cut-offs and model identifiers live in versioned files; changing one means a new version name.

## Data layout [observed in my sample zip: 2 sessions × 2 strategies]
```
ama__agents_full__20261201-212801/           (full run: 66 sessions; sample zip holds ama_text2sql_90 and ama_web_187)
    ama_episode_manifest.json   params + sessions[]: session_id, conv_id, episode_id, domain, task_type,
                                serialized_token_count, num_ingest, num_queries, source_sha256
    agent_run_sessions.json     frozen list of session ids
    run_info.json  logs/{rag,episodic}.log
    raw/ama_bench/<ama_text2sql_N | ama_web_N>/<rag|episodic>/seed1337/
        config.json conversation.json evaluation.json retrieval.json writes.json timings.json
        metrics.json memory_state.json tool_replay.json status.json hidden_states/ checkpoints/ memory_dump/
```
- **One session = one agent trajectory (episode)** with **12 questions** (66 sessions × 12 = **792 questions per strategy**; 51 TEXT2SQL/`spider2`, 15 WEB/`webarena`; 665 to 32,404 serialized tokens; 9 to 31 ingest turns). The trajectory is ingested once, then 12 query turns are asked; **query turns do not write back**. The 12 questions of a session share the memory store and are **correlated**: cluster statistics by `session_id` (66 clusters at most).
- **Discover strategies from the folders**, not from `run_info.json` (it listed only one strategy per run). A session counts as complete for a strategy only if `status.json` says `EVALUATED`. Failed sessions have `status` ≠ `EVALUATED` and may lack `evaluation.json`. Per my status report **16 RAG and 13 Episodic sessions failed (GPU out of memory) and are being retried** with a memory-efficient attention fix, so the numbers of complete sessions will change: the tool must be re-runnable on the same output folder, judging only new items (cache).
- Accept as `--root` any of: the run root, its `raw/ama_bench` directory, or a single session folder. Full runs live under `full_benchmark_runs/` [UNKNOWN → Phase 0: confirm real paths].
- **Query turn (`conversation.json`, role `query`, 12 per session)**: `turn_id` (`q00_cf4ede8a`, last 8 hex of the question uuid), `observation` (the question), `prompt`, `response`, `expected_answer` (**long free text**: WEB golds are 3 to 25 words, TEXT2SQL golds 29 to 214 words), `category` ∈ `recall` | `causal` | `state_updating` | `state_abstraction` (AMA types **A/B/C/D**, also in `turn_metadata.ama_type`), `turn_metadata` with `tool_use_competency` (`tool_output_recall` seen), `question_uuid`, `domain`, `task_type`, `episode_id`, `benchmark_rule`; **`evidence_turn_ids` is empty for every query** (no id-level evidence exists: **there is no id-level recall in AMA**). `strategy_specific`: `format_ok`, `closed_tag`, `parsed_output`, `prompt_tokens`, `completion_tokens`, `prompt_format: tagged_prefill_v1`, `answer_prefill: <output>`. Generation `max_new_tokens` is 256.
- **Ingest turns** (`role: ingest`, ids `T0000…`): `Step N:\nAction: …\nObservation: …` text, up to about 5,100 characters (WEB accessibility trees) per turn.
- `evaluation.json` → `turn_evals[]` (12): `turn_id`, `task_id`, `category`, `task_success`, `answer_accuracy` (token F1), `metric: ama_match`, `details` {`extracted_answer`, `gold_used`, `success`, `success_lenient`, `content_hit`, `exact`, `contains_gold`, `token_f1`, `numeric_match`, `gold_numeric`, `abstained`, `answer_tokens`, `gold_tokens`, `ama_type`, `scoring_version: ama_proxy_v1`, `proxy_scope: lexical_proxy_not_official_judge_score`}, `judge: null`, `retrieval: null`. `config.json` → `evaluation.judge` is `{enabled: false, kind: none}`; `rag.top_k` and `episodic.top_k` are 5.
- `retrieval.json` (12 entries, one per query): `retrieved_items[]` (always 5) with `memory_id`, `rank`, `score`, `content`, `source_turn_ids`; Episodic items also `is_reflection` and component scores; items are whole ingest turns (about 1,300 to 5,000 characters each), so **one query's context is about 5,000 to 13,000 characters** [observed range 5,010 to 11,742] and tokenizes badly (accessibility trees, SQL, JSON).
- **Observed in the sample (to be verified at scale in Phase 0):** retrieval is often **insensitive to the question**: in `ama_web_187` RAG returned 9 distinct top-5 sets over the 12 questions and Episodic only 4 (one identical set for 6 questions), while `ama_text2sql_90` had 12 distinct sets for both. Both strategies scored 0/12 and 1/12 task success on the lexical proxy; answers were often one word ("3", "Yes") against golds of a sentence or more.
- **The official AMA scorer is an LLM judge (Qwen3-32B) that the AMA README calls lenient in some domains.** Our Selene judge is a different judge. **Never present our numbers as comparable to the paper's.**

## What differs from LoCoMo and AdaMem (design deltas)
| Topic | LoCoMo / AdaMem | AMA pipeline |
|---|---|---|
| Unit | session with many questions / one task per folder | one trajectory per session, 12 questions; cluster by `session_id` |
| Gold | short fact(s) | long multi-part free text; counts, step numbers, ordered lists, SQL/table identifiers |
| Labels | category (LoCoMo), `memory_category` and difficulty (AdaMem) | `ama_type` A to D (+ `tool_use_competency`), `domain` (TEXT2SQL, WEB), `task_type`, episode length bucket |
| Abstention | LoCoMo: abstained answers skip call 1 and score 0. AdaMem: not skipped (rejection tasks) | **No rejection tasks**; the gold is always answerable, so an abstained answer ("No information available") **skips call 1 with `answer_score = 0`, `skip_reason = abstained`**, as in LoCoMo. Empty answer: `skip_reason = no_answer` |
| Call 1 flag | `fully_resolved` / `uses_outdated_fact` | `complete` flag (all key items of the gold present: true/false), see 1.2 |
| Call 2 | all fact questions | **all non-skipped questions**; context is long, so a larger budget (1.3) |
| Id-level evidence | recall/precision/MRR | **none** (`evidence_turn_ids` empty); replaced by judged context support plus model-free anchor coverage (section 2) |
| Date / stale diagnostic | `date_resolved` / stale check | **gold-anchor coverage** in the answer and in the context (section 2) |
| Existing scorer | `v2_strict` / `adamem_hybrid_v1` | `ama_proxy_v1` (lexical, kept as a column) |

## 1. The judge (step 1) [spec]

### 1.1 Items
One item = one query turn of one run. `collect_items(root, strategies)` builds `item_id = ama|<session_id>|<strategy>|<seed>|<turn_id>` with: `question`, `gold` (`expected_answer`), `extracted_answer` (from `evaluation.json` details; fallback `strategy_specific.parsed_output`, then tag-parse `response`), `ama_type`, `category`, `domain`, `task_type`, `episode_id`, `session_id`, `seed`, `turn_id`, `question_uuid`, `serialized_token_count` and `num_ingest` (from `config.json` → `session_metadata` or the manifest), `format_ok`, `closed_tag`, `completion_tokens`, `prompt_tokens`, and the **context** from the same adapters as LoCoMo and AdaMem (RAG and Episodic: `retrieved_items` by rank; MEM1: the `<IS>` state the query saw; reuse the adapters, adapting only id conventions).
Skips for call 1: empty/missing answer (`no_answer`) and an abstained answer (`abstained`, detected with the same rule as `ama_proxy_v1` `details.abstained`, which is the answer being the sentinel "No information available" after normalization; reuse that function). Both score 0 and are counted separately in the output.
Only sessions with `status = EVALUATED` are collected; others are listed under `excluded` with the reason.

### 1.2 Call 1: answer correctness (0 to 5)
Input: question, `ama_type`, domain, gold, the answer. Output JSON:
```json
{"score": 0-5, "complete": true|false, "reason": "one sentence"}
```
Same 0 to 5 anchors as LoCoMo and AdaMem (5 every key fact in the gold present and nothing contradicting; 4 core correct, one minor gap; 3 mostly correct but one important element missing or vaguer than the gold; 2 some correct relevant information but the main answer incomplete or partly wrong; 1 mostly wrong with a trace of relevant information; 0 wrong, contradicting or unrelated), same general rules (meaning not wording; extra correct detail is fine; do not reward length; no outside knowledge). `complete` is true only if **every** item, step, number or column the gold names is present. File `evaluator/judge_prompts/ama_answer_v1.md` with **type rules**:
- **A recall (tool output recall):** the specific values, steps, names or ordered items asked for must match. Every requested item counts: a list missing half its items scores ≤ 2. Step numbers, counts, ids and units must be exact; a wrong number is score ≤ 2.
- **B causal (input/output association):** the stated cause or consequence must match the gold's. A correct action with a wrong reason is ≤ 2; a different but equivalent phrasing of the same cause is fine.
- **C state updating (historical tracking):** the final or counted value must match exactly (counts, final state, which step). A one-off numeric answer is correct or wrong; do not give 3 for "close".
- **D state abstraction (structured summary):** the summarised pattern or property must match the gold's meaning; extra detail is fine, a contradicted property is ≤ 1; partial coverage of a multi-part summary scores 2 to 3.
- The gold may use "Step N" references; an answer that cites different step numbers but states the same content scores by content unless the question asks for the step number itself.
- The answer may be cut off at the generation limit (`completion_tokens` near 256): judge what is there; do not penalize beyond missing content.
- Few-shot file `ama_fewshot_v1.json`: **synthetic** examples (not from AMA data), covering types A to D and several score levels, including a one-word answer against a sentence-long gold and a partially complete list.

### 1.3 Call 2: context support (0 to 5)
Input: question, gold, context excerpts with **neutral ids `E1..En`**. Output `{"score":0-5,"supporting_ids":[…],"reason":"…"}`; anchors as in LoCoMo (5 everything needed to produce the gold is stated or directly derivable; 4 present with a small inference; 3 most present; 2 some; 1 tangential; 0 nothing). For **counting and tracking questions (type C)** the judge must decide whether the **retrieved excerpts alone** allow the count or final state, not whether the answer is plausible; if the excerpts show only part of a sequence that the gold counts over, the score is ≤ 3.
**Context budget:** AMA excerpts are long, so the 3,000-token budget of the other judges would drop most of them. Use a configurable `ctx_budget_tokens`, default **6,000** [decision: confirm after the Phase 3 dry-run], measured with the **judge's own tokenizer**; drop lowest-ranked excerpts first; never cut an excerpt silently: if a single top-ranked excerpt alone exceeds the budget, truncate it with an explicit marker and record `ctx_truncated = "item_cut"`; otherwise `ctx_truncated = "items_dropped"`; record how many items were used. The Phase 3 dry-run must report the **share of items truncated at budgets 3,000, 6,000 and 8,000** and the prompt token distribution; if more than 10% are truncated at the chosen budget, ask me before running. Skip call 2 only when call 1 was skipped for `no_answer`; abstained answers still get call 2 (the context call is about the evidence, not the answer), and this is the only way to tell "evidence missing, correctly abstained" from "evidence present, abstained".

### 1.4 Shared mechanics
Same as LoCoMo/AdaMem, by import: strict JSON with one retry, integer 0 to 5 validation (invalid = parse failure = missing, never 0), `max_new_tokens` 160 / 128, greedy, cache key = sha256(model id + revision + prompt, few-shot and cut-off hashes + call type + canonical inputs), append-only JSONL cache, resume, `--shard i/n`, length-sorted batching, `--limit`, `--dry-run`, `--mock`. Because the cache is content-keyed, **re-running on a root that gained completed sessions (after my retries) judges only the new items**; test this. Derived classes from the cut-off file: `answer_class` correct/partial/incorrect; `ctx_class` answerable/partial/not_answerable.

### 1.5 Calibration helper
Same as the other judges: `--export-calibration N` (default 100) writes a blind stratified CSV (`ama_type` × strategy × judge score band, and both domains), `--score-calibration labeled.csv` reports exact and within-one agreement, quadratic-weighted kappa, Spearman, a 6×6 confusion matrix, agreement on derived classes, largest disagreements, versus the judge and versus `ama_proxy_v1` (`success`, `token_f1`). Ensure all four types A to D and both domains are represented. Because AMA golds are long, the export shows question, gold and answer in full (no truncation).

### 1.6 Blindness
No strategy names or paths in prompts; **excerpts `E1..En` only**; the mapping to real memory ids is stored in the output. Reflection excerpts (Episodic) are shown as plain text without any marker. Phase 0 reports whether the finished LoCoMo judge showed raw ids in call-2 prompts (if yes, tell me; do not change LoCoMo without approval).

### 1.7 Output (new directory outside the run root)
`full_benchmark_runs/_judge_outputs/ama_judge_<judge_tag>_<prompt_version>/`: `items.jsonl` (item fields, `answer_score`, `answer_class`, `complete`, `answer_reason`, `skip_reason`, `ctx_score`, `ctx_class`, `ctx_supporting_ids` (real ids), `ctx_excerpt_map`, `n_ctx_items`, `n_ctx_items_used`, `ctx_truncated`, `ctx_reason`, `parse_status` per call, raw outputs, `latency_s` {answer, ctx}, `cache_hit`), `run_info.json` (judge model, revision hash, quantization, prompt/few-shot/cut-off hashes, `ctx_budget_tokens`, command, counts, skip counts by reason, score histograms, timings, GPU, `excluded` sessions with reasons), `cache.jsonl`. Run folders untouched (tested).

### 1.8 CLI
```
python scripts/judge_ama.py \
    --root full_benchmark_runs/ama__agents_full__20261201-212801 [--root <sample root> ...] \
    --strategies rag episodic [mem1] --out full_benchmark_runs/_judge_outputs \
    --model AtlaAI/Selene-1-Mini-Llama-3.1-8B --quant 4bit --batch-size 4 \
    --ctx-budget-tokens 6000 [--shard 0/2] [--limit N] [--dry-run] [--mock] \
    [--export-calibration 100 | --score-calibration labeled.csv]
```
[repo] `scripts/judge_ama.py` may already exist as a disabled hook stub (the AMA plan mentions it). If so, extend it in place only after reporting what it contains; do not change its existing behavior without asking.

## 2. Model-free diagnostics (step 2) [spec]
`evaluator/ama_diagnostics.py`: pure, deterministic, no model, computed per item.
- **Gold anchors:** extract from the gold the checkable tokens: integers and decimals, `Step N` references, quoted strings, identifiers (snake_case, CamelCase, dotted names, table/column names), and all-caps tokens. Normalize with the benchmark's existing normalizer. Count-type answers ("Three Submit clicks") also map number words to digits (one to ten), and nothing else.
- Outputs: `anchors` (list), `answer_anchor_recall` (fraction of anchors found in the answer), `context_anchor_recall` (fraction found in the retrieved context text, the model-free proxy for "evidence present", **because no evidence ids exist**), `answer_truncated` (`closed_tag` false or `completion_tokens` ≥ `max_new_tokens` − 2), `abstained`. If the gold has no anchors, the values are `null`, never 0.
- **Retrieval diagnostics per session and strategy:** number of **distinct retrieved sets** over the 12 questions, mean pairwise Jaccard of retrieved turn-id sets between questions (question-insensitivity), share of retrieved items that are reflections (Episodic), `reflection_only_coverage` (an anchor appears only in reflection text and not in any raw turn), and the position of retrieved turns in the trajectory (early/middle/late thirds) versus the position of the turns that contain the anchors.
- Never guess: an ambiguous overlap is not a hit. These are **diagnostics beside the judge**, not replacements.
Tests with fixtures from the two sample sessions: WEB gold "Three Submit clicks." with answer "3" → anchor recall 1.0 (number word); "Steps 12, 13, and 14." answered "Step 12" → recall 1/3; a gold without anchors gives `null`; an abstained answer; the distinct-set counts of the two sample sessions (RAG 9 and 12, Episodic 4 and 12).

## 3. Judged analysis (step 3) [spec]
`scripts/analyze_ama_judged.py --root <run_root> [--root ...] --judge-dir <dir> [--strategies ...] [--out <dir>]` (CPU only; new files `analysis_ama_judged.txt/.json`, `questions_merged.csv`); it does not modify existing analysis scripts.
**Scope control:** compare only sessions **complete (`EVALUATED`) for every compared strategy** and list the excluded ones; if a question-level failure exists inside a complete session, exclude that question and list it; print the Episodic importance rule from `config.json` and warn on mixed rules; print sample vs full clearly (the sample has 2 sessions, so any interval is meaningless; say so); never mix sessions into a "strategy total" that differ between strategies.
**Sections** (same structure as the LoCoMo and AdaMem judged analyses, adapted):
A. Coverage and validity: sessions and questions per strategy, excluded sessions, judge model/revision, parse failures, skips by reason, `ctx_budget_tokens`, share truncated, `format_ok`/`closed_tag` rates.
B. Correctness: headline = **mean judge score (0 to 5)**, rate ≥ 4, threshold sensitivity (≥ 3, ≥ 4, = 5), `complete` rate, score distribution, by **`ama_type` A to D**, by `domain` and `task_type`, by **episode length bucket** (`serialized_token_count` terciles), by answer length; `ama_proxy_v1` (`success`, `token_f1`, `contains_gold`) alongside with a judge-vs-proxy cross-table and Spearman. Wilson CIs for rates and a **cluster bootstrap by `session_id`** (fixed seed) for means, rates and differences.
C. Paired comparison: mean paired score difference with cluster-bootstrap CI and Wilcoxon signed-rank; binary (≥ 4) both / only A / only B / neither with an exact sign test (note the sign test treats questions as independent, so also give the cluster-bootstrap CI of the difference); win/loss/tie per type and domain.
D. Evidence and coverage: mean `ctx_score`, `ctx_class` rates, **answer score by `ctx_class`** (reader skill given coverage), `context_anchor_recall` and its agreement with `ctx_class`, question-insensitivity (distinct retrieved sets, Jaccard), by type and domain; Episodic reflection share and `reflection_only_coverage`; `ctx_supporting_ids` position within the trajectory.
E. Failure taxonomy per question: `correct_with_evidence`, `correct_without_evidence`, `evidence_present_wrong`, `evidence_present_abstained`, `evidence_missing_abstained`, `evidence_missing_wrong`, `format_failure`, plus `truncated_answer` (answer cut at the generation limit and judged < 4) and `answer_too_short` (answer ≤ 3 words against a gold of ≥ 10 words and score < 4); partial answers a separate column.
F. Efficiency: ingest time per turn (median, p95, Episodic reflection turns separately), retrieval and generation latency, prompt and completion tokens, memory size, **ingest cost versus `serialized_token_count`**; same GPU caveat (RAG and Episodic ran in parallel on different GPUs, so latencies are not comparable between the two).
G. Strategy-specific: Episodic importance statistics (mean, sd, rule) and importance-vs-anchor-turn ranking; RAG rank of the anchor turns; MEM1 `format_ok`, state tokens (512 limit, so loss of detail is expected for SQL results; report it as expected, not as a bug), stray tool calls, `ctx_score` on the `<IS>` state; "n/a: no run" otherwise.
H. Review lists: top N items where judge and proxy disagree, where `context_anchor_recall` and `ctx_class` disagree, and the lowest-scored items per type with their question, gold, answer and retrieved turn ids.
Every table shows n. State in the header that **Selene-judged scores are not comparable to AMA's published Qwen3-32B judge numbers**.

## 4. Phased plan

### Phase 0: inspect (read-only)
Read the **finished LoCoMo and AdaMem implementations** (`evaluator/locomo_judge.py`, `evaluator/adamem_judge.py`, their scripts, prompts, cut-off configs, judged-analysis scripts and docs, and their judge output folders) and report: what is reusable by import, what is benchmark-specific, the real Selene behavior seen (score histograms, parse failures, whether 0 and 1 were used, calibration result if any, the real call latencies), prompt-format adaptations you had to make, and whether excerpt ids were neutral in LoCoMo. Read `benchmarks/ama_bench.py` (or the real name), `evaluator/ama_metrics.py` / the `ama_proxy_v1` scorer (normalizer, `abstained` rule), `scripts/run_ama.py`, `scripts/analyze_ama*.py`, `docs/ama_inspection.md`, and whether `scripts/judge_ama.py` exists. Inspect the AMA run folders read-only: sessions per strategy and how many are `EVALUATED`, which sessions failed and whether they were retried (**ask me whether the retry has finished before the full judging run**), answer length and golds by type and domain, how often `closed_tag` is false or completions reach the limit, the **per-question retrieved-set repetition at scale** (verify my sample observation), the token length of contexts with the **Selene tokenizer**, and whether any `tool_replay.json` is non-empty. Run existing tests.
Report discrepancies with my [observed] notes, the unknowns, and questions (for example: the type/domain counts; whether gold answers contain markup; whether `abstained` is the only abstention form). Stop.

### Phase 1: judge module (no real model)
`evaluator/ama_judge.py` (importing shared functions), `evaluator/judge_prompts/ama_answer_v1.md`, `ama_context_v1.md`, `ama_fewshot_v1.json`, `configs/ama_judge_cutoffs_v1.yaml` (copied from existing). Tests (`tests/test_ama_judge.py`): item collection on the real-shaped sample fixtures with all three root forms; failed/incomplete sessions excluded and listed; abstained and empty answers skip call 1 (and abstained still gets call 2); prompts contain no strategy names, paths or raw ids (`E1..En` only) and map back; budget truncation behaviors (`items_dropped`, `item_cut`) recorded; parser edge cases as in the other judges; resume, shards, **incremental re-run after a session is added**, cache keys; derived classes; run folders unchanged after a mock run.
**Acceptance:** all tests pass, LoCoMo and AdaMem tests still pass, no existing file changed (or a refactor proposed and approved first).

### Phase 2: diagnostics
`evaluator/ama_diagnostics.py` and `tests/test_ama_diagnostics.py` with the cases above. **Acceptance:** tests pass; no existing file changed.

### Phase 3: judge script
`scripts/judge_ama.py` with `--mock`, `--dry-run`, `--limit`, shards, calibration export and scoring. Run `--dry-run` on the **sample** root and on the **full** root: item counts per strategy and type, skips, prompt token statistics, **truncation share at 3,000 / 6,000 / 8,000**, the number of calls, and an **estimate of GPU time from the measured LoCoMo and AdaMem latencies scaled by prompt length** (clearly marked as an estimate; AMA call 2 prompts are several times longer than AdaMem's, and I expect about 3,100 calls for 792 questions × 2 strategies). **Acceptance:** mock run on the sample folders produces the output files; tests pass.

### Phase 4: judged analysis
`scripts/analyze_ama_judged.py` per section 3, tested on a synthetic multi-session run with a mock judge, on the real sample folders, and with a MEM1 fixture. **Acceptance:** all sections print, "n/a: no run" where needed; statistics functions have fixed-seed tests.

### Phase 5: real run (only after my approval)
1. **Sample first:** run the real judge on the 2 sample sessions (48 items, about 96 calls); report histogram, latency per call type, truncation, and 5 examples (one per type A to D plus one abstained), and **wait for my OK**. Then give the measured time estimate for the full run.
2. Full run on Kaggle in **shards across the two T4s, in chunks that fit a session limit** (use `--limit`/shards and the resumable cache); merge. I label the calibration sample (0 to 5) and you run `--score-calibration`.
3. Analysis, then `docs/AMA_JUDGED_ANALYSIS.md` with tables, sample sizes, judge model and revision, calibration result and limits. Do not pick conclusions to favor any strategy. State which sessions were complete for each strategy when judged; if retries finished later, re-run incrementally and note it.

## 5. Definition of done
- Tests for the AMA judge, diagnostics and analysis pass together with all existing tests (LoCoMo and AdaMem included); run folders and existing results untouched.
- Same judge model, scale, mechanics, cut-offs and blindness as the other judges, with AMA type rules, a context budget measured and justified, and no id-level evidence assumed.
- MEM1 supported in adapters and analysis, tested on a fixture.
- After approval: judge output for the sample and the complete full-run sessions, calibration agreement, and the judged analysis in new folders.

## 6. Known risks
- **Long contexts:** 5 whole turns (up to 13,000 characters of accessibility trees or SQL) may exceed what an 8B 4-bit judge on a T4 handles at batch size; measure memory and speed in the sample run; reduce the batch size before reducing the budget.
- **Long golds:** a judge may under-score a correct, shorter paraphrase or over-score a long partial answer; calibration must cover all four types and both domains, and the `complete` flag lets the analysis separate "right but incomplete".
- **Type C (counts and tracking)** needs information spread over the trajectory; call 2 may say "answerable" when only a fragment is retrieved; compare with `context_anchor_recall`.
- **One-word answers** (observed) come from the shared short-answer prompt; this lowers all strategies and is a prompt effect, not a memory effect (kept unchanged by my decision); the taxonomy reports `answer_too_short`.
- **Retrieval insensitivity** (observed in `ama_web_187`) can make a strategy look worse for reasons unrelated to memory content; the diagnostics measure it.
- **Incomplete runs:** 16 RAG and 13 Episodic sessions had failed; compare only sessions complete for all strategies.
- **Not comparable** to the AMA paper (different judge, small backbone, 4-bit, restricted domains, ≤ 32k-token episodes).
- Episodic used `heuristic_v1` importance; the analysis prints the rule.

## 7. Report format after every phase
1. Files read, created, changed. 2. Commands run and trimmed output. 3. Tests pass/fail. 4. Discrepancies between this prompt and the repo. 5. Decisions needed from me. 6. Proposed next phase.
