# Agent prompt (revision 2): LoCoMo judge pipeline (0 to 5 scores), date-resolution diagnostic, and judged analysis

Paste everything below into the VS Code agent with the AdaMem Phase 1 repo open.
Tags: **[user]** my decision · **[spec]** what to build · **[repo]** my belief about the code, so verify · **[UNKNOWN → Phase 0]**.


You are working in the AdaMem Phase 1 repository. **The repository is the source of truth**; anything tagged [repo] is a belief to check. Read `CLAUDE.md` and `docs/ADAMEM_PHASE1_PROJECT_HANDOFF.md` first if they exist.

## Goal
Add better LoCoMo evaluation that works for **RAG, Episodic and (later) MEM1**, computed **offline from saved run folders**, with no rerun of the memory agents:
1. an LLM judge giving **0 to 5 scores** (`evaluator/locomo_judge.py` + `scripts/judge_locomo.py`), resumable and cached, writing only new files;
2. a deterministic `date_resolved` diagnostic for relative date expressions (`evaluator/date_resolution.py`);
3. an extended analysis script (`scripts/analyze_locomo_judged.py`) that reads the judge file plus the existing artifacts and produces the tables and failure taxonomy below.

## Decisions [user]
- **Judge model: `AtlaAI/Selene-1-Mini-Llama-3.1-8B`** (Llama-3.1-8B based, judge-tuned), 4-bit (NF4, fp16 compute), temperature 0. The answerers are Qwen2.5-7B, so the judge is a different family. One fixed judge model, revision and prompt version for **all** strategies.
- **Scores are integers 0 to 5** (no half points) for both judge calls.
- The judge **runs on GPU (Kaggle T4s)**; my laptop (i5, 12 GB RAM, no GPU) cannot run an 8B model. So the judge script must run standalone on Kaggle with minimal dependencies (`torch`, `transformers`, `bitsandbytes`, `accelerate`), taking a copy of the results folder as input. The **analysis script runs on CPU** from the judge output files only.

## Rules
1. **Phase 0 is read-only.** After each phase stop, report (format at the end) and wait for my OK.
2. **Ask before** any architectural change (signatures of existing evaluators, the runner, label semantics, new dependencies) and **before any real-model run** (the Selene run). Unit tests and mock-judge runs are fine.
3. **Never write inside the run folders** (`full_benchmark_runs/...`), never edit `evaluation.json`/`metrics.json` or any existing result, config or dataset. All outputs go to a **new output directory outside the run root**. Existing scoring (`v2_strict`) stays unchanged.
4. **Keep MEM1 in every table, script and test**: it uses the same interfaces. Where there is no MEM1 run yet, print "n/a: no run".
5. The judge must be **blind**: strategy names and file paths never appear in judge prompts.
6. **Do not implement**: the F1 tie margin, strengths-list significance gating, a shared short-answer prompt (all postponed by me). The analysis script must not include the old auto "strengths/weaknesses" list.
7. Prompts, constants, cut-offs and model identifiers live in versioned files, not hard-coded; changing a prompt or cut-off means a new version name (`..._v2`).

## Data layout [repo; verify in Phase 0]
**Run root** (where the full LoCoMo run for RAG and Episodic is stored):
```
full_benchmark_runs/locomo__agents_full__20261201-212801/
    run_info.json                 what ran, per strategy: model, config hash, status, times
    agent_run_sessions.json       frozen session list (identical for both strategies)
    locomo_*manifest.json         frozen window selection
    logs/
    raw/locomo/<session>/<strategy>/seed1337/      <- one conversation run per session folder
```
A single session folder (for example `locomo_conv-26_s06/<strategy>/seed1337/`) may also be passed on its own (zip layout without `raw/locomo`). `collect_items` must accept any of: the run root, the `raw/locomo` directory, or a single session folder, by globbing for `<session>/<strategy>/seed*/`.
A session counts as **complete** for a strategy only if its `status.json` says `EVALUATED`; use `agent_run_sessions.json` as the frozen session list.

Files I have seen in a real session folder:
- `conversation.json`: list of turns. Query turns have `turn_id`, `role: query`, `observation` (question), `prompt`, `response` (e.g. `<output>Yesterday</output>`), `expected_answer`, `category`, `turn_metadata` (`category_id`, `qa_index`), `evidence_turn_ids`, `success`, `score`, `strategy_specific` (`parsed_output`, `format_ok`, `closed_tag`, `prompt_tokens`, `completion_tokens`).
- `evaluation.json`: `turn_evals[]` with `task_success`, `answer_accuracy`, `details` (`extracted_answer`, `abstained`, `f1`, `success_lenient`, `date_gold`, `date_exact`, `content_hit`, `scoring_version`, ...), `judge: null` (slot exists but is **not** to be filled), `retrieval` (`precision`, `recall`, `mrr`).
- `retrieval.json`: per query `retrieved_items[]` with `memory_id`, `score`, `rank`, `content`, `source_turn_ids`; Episodic items also have `is_reflection` and component scores.
- `writes.json` (per ingest turn; Episodic includes `importance_rule`, `importance`, features), `timings.json` (`per_turn`: retrieval, generation, write latency, total), `config.json` (model, session metadata incl. `session_dates`, `_episodic_importance`), `metrics.json`, `memory_state.json`, `hidden_states/`.
- The session date string looks like `"8:18 pm on 6 July, 2023"` and is in `config.json` → `session_metadata.session_dates`.
- **MEM1 [UNKNOWN → Phase 0]:** locate, in an existing MEM1 run (for example the 1.5B contract pilot folder `experiments_locomo_mem1_15b_pilot/`, or a mock MEM1 run), where the `<IS>` state that the query saw and the parsed `<output>`/`<answer>` are stored. Use that run as a test fixture.

## 1. The judge (step 1) [spec]

### 1.1 Items
One **item** = one scored query turn of one run. Built by `collect_items(root, strategies)`:
`item_id` = `locomo|<session>|<strategy>|<seed>|<turn_id>`; fields: `question`, `gold` (`expected_answer`), `extracted_answer` (from `evaluation.json` details; fallback to `strategy_specific.parsed_output`, then a tag parse of `response`), `category_id`, `session_date`, `strategy`, `session_id`, `conv_id`, `seed`, `turn_id`, `evidence_turn_ids`, and **context** from a strategy adapter:
- RAG and Episodic: the `retrieved_items` (id, rank, text), ordered by rank;
- MEM1: the single `<IS>` state text that the query saw (id `is_state`);
- adapters sit in a small registry (`get_context(strategy, run_dir, turn_id)`) so a new strategy needs only a new adapter.

Items with an empty or missing extracted answer are not judged for call 1: `answer_score = 0`, `skip_reason = no_answer`. Items whose deterministic `abstained` flag is true also skip call 1: `answer_score = 0`, `skip_reason = abstain`. (Call 2 still runs for both.) Skipped items keep their reason so the analysis can show the mean score over all questions and over answered questions separately.

### 1.2 Two judge calls per item, both scored 0 to 5
**Call 1: answer correctness.** Input: question, gold, extracted answer (only), category, session date. Output JSON:
```json
{"score": 0-5, "fully_resolved": true|false|null, "reason": "one sentence"}
```
Rubric (store as `evaluator/judge_prompts/locomo_answer_v1.md`), integer anchors:
- **5** all key facts of the gold are present and nothing contradicts it.
- **4** the core answer is correct; a minor detail is missing or imprecise and it does not change the answer.
- **3** mostly correct, but one important element is missing, or it is vaguer than the gold.
- **2** contains some correct, relevant information, but the main answer is incomplete or partly wrong.
- **1** mostly wrong or off-target, with only a trace of relevant information.
- **0** wrong, contradicts the gold, or unrelated.
General rules: judge meaning, not wording or length; extra correct detail is fine; do not reward length; do not use outside knowledge.
Category rules: **category 2 / date answers**: a relative expression ("yesterday", "last week", "two weeks ago") scores as if correct if, resolved against the session date, it denotes the same day or period as the gold; set `fully_resolved` to true only if the answer itself states an absolute date at the granularity asked, false if it is relative, `null` for non-date questions. **Category 3 (open-domain)**: the gold may contain a short explanation; score the conclusion (yes, no, likely, a value) against the gold. **Category 1 (multi-hop)**: every part is required, so a missing part caps the score at 3.

**Call 2: context support** ("is the evidence available?"). Input: question, gold, the context excerpts (each with its id), session date. Output JSON:
```json
{"score": 0-5, "supporting_ids": ["..."], "reason": "one sentence"}
```
Rubric (`locomo_context_v1.md`): how completely does the context contain what is needed to derive the gold answer (resolving relative dates with the session date)?
- **5** all needed information is stated explicitly; **4** all needed information is present but a small inference is needed; **3** most of it is present, one important piece missing; **2** some relevant information, the answer cannot be derived; **1** only tangentially related; **0** nothing relevant.
`supporting_ids` lists the excerpt ids that carry the information (may be empty). If the context exceeds the budget (default 3,000 tokens, configurable), drop the lowest-ranked items first (never truncate mid-item) and record `ctx_truncated` and `n_ctx_items_used`.

**Few-shot examples** (`locomo_fewshot_v1.json`) are **synthetic** (not from LoCoMo), cover several score levels (for example 5, 3, 1, 0 for call 1 and 5, 2, 0 for call 2), include one relative date resolved correctly and one verbose-but-correct answer. Keep them short.

**Selene specifics [UNKNOWN → Phase 0]:** read the model card for the recommended prompt/response format and chat template (the model was trained and evaluated with Likert-style absolute scoring; its scale convention may be 1 to 5). If the card's format differs from plain JSON, adopt it and add a parser; the stored schema stays the same. Include in the real tiny test (after my approval) a check that the model actually uses the whole 0 to 5 range, in particular that it gives 0 where appropriate. If it never outputs 0 or 1, report this to me with examples instead of silently remapping.

### 1.2a Derived labels (fixed cut-offs, versioned in `configs/locomo_judge_cutoffs_v1.yaml`)
- Call 1: `answer_class` = `correct` if score ≥ 4; `partial` if 2 to 3; `incorrect` if 0 to 1. Headline rate = share with score ≥ 4.
- Call 2: `ctx_class` = `answerable` if score ≥ 4; `partial` if 2 to 3; `not_answerable` if 0 to 1.
These cut-offs are fixed **before** looking at any result. The analysis also shows a threshold-sensitivity table (score ≥ 3, ≥ 4, = 5) so conclusions can be checked against the cut-off choice.

### 1.3 Parsing and robustness
Strict JSON extraction (first balanced `{...}`), then a regex fallback, then **one** retry with an appended "return only the JSON object" instruction; otherwise `parse_status = failed`, the raw output is kept, and the item is counted as **missing** (never as score 0). The score must be an integer 0 to 5: accept `4`, `"4"`, `"4/5"`; a non-integer (for example 3.5) or out-of-range value is a parse failure. Constrain `max_new_tokens` (call 1: 160, call 2: 128). Greedy decoding.

### 1.4 Caching, resume, sharding
- Cache key = sha256 of (judge model id + revision hash + prompt file hash + few-shot file hash + call type + canonical input fields). Store as append-only JSONL (`cache.jsonl`) flushed per batch; a restart skips keys already present. Output is deterministic and safe to interrupt.
- `--shard i/n` splits items by a stable hash so two T4s can run two processes into separate shard files; the analysis script (or a `--merge` option) combines shards.
- Batching: sort by prompt length, batch size configurable (default 8, left padding), keyed results so order never matters; log tokens per second.
- `--limit N`, `--dry-run` (builds items and prompts, prints counts and token statistics, no model), `--mock` (deterministic mock judge for tests: call 1 returns 5 if the normalized gold is contained in the answer, 2 if some gold tokens overlap, otherwise 0; call 2 likewise on the context).

### 1.4a Calibration helper (same script)
`--export-calibration N` writes a **stratified** CSV (category × strategy × judge score band, default N = 100) with question, gold, answer, session date, and empty `human_score` (0 to 5) and `human_ctx_score` (0 to 5) columns, **without showing the judge score** (blind), plus a separate key file. `--score-calibration labeled.csv` reports agreement between my scores and the judge, and between my scores and the strict scorer: exact agreement, within-one agreement, **quadratic-weighted Cohen's kappa**, Spearman correlation, a 6×6 confusion matrix, agreement on the derived classes, and the list of the largest disagreements. I will label about 100 items myself.

### 1.5 Output (new directory, outside the run root)
Default `--out`: a sibling of the run root, for example `full_benchmark_runs/_judge_outputs/locomo_judge_<judge_tag>_<prompt_version>/`.
- `items.jsonl`: one line per item with the item fields, `answer_score`, `answer_class`, `fully_resolved`, `answer_reason`, `skip_reason`, `ctx_score`, `ctx_class`, `ctx_supporting_ids`, `ctx_reason`, `ctx_truncated`, `n_ctx_items_used`, `parse_status` per call, raw outputs, per-call latency, `cache_hit`;
- `run_info.json`: judge model id, **model revision commit hash**, quantization, prompt, few-shot and cut-off file hashes, command line, counts (items, judged, cached, skipped by reason, parse failed), score histograms, timings, GPU info;
- `cache.jsonl`.
Run folders are opened read-only; a test must assert the raw tree is unchanged after a run.

### 1.6 CLI
```
python scripts/judge_locomo.py \
    --root full_benchmark_runs/locomo__agents_full__20261201-212801 [--root <another run root> ...] \
    --strategies rag episodic [mem1] \
    --out full_benchmark_runs/_judge_outputs \
    --model AtlaAI/Selene-1-Mini-Llama-3.1-8B --quant 4bit --batch-size 8 \
    [--shard 0/2] [--limit N] [--dry-run] [--mock] \
    [--export-calibration 100 | --score-calibration labeled.csv]
```

## 2. Date resolution diagnostic (step 2) [spec]
`evaluator/date_resolution.py`: pure, deterministic, no model.
`resolve_answer_date(answer, session_date, reference_date=None) -> dict` and `compare_to_gold(answer_info, gold, session_date) -> dict`, reusing the existing date parsing in `evaluator/locomo_metrics.py` (`parse_dates`, `date_match`, the qualifier set) rather than duplicating it.
- Understand relative expressions: yesterday, today, tomorrow, last/next week, weekend, month, year, "N days/weeks/months/years ago", "last Friday", "the week before <date>", "the Sunday before <date>", bare month, bare year.
- Output: `relative_expression` (matched text or null), `resolved_interval` (start, end, granularity: day, week, month, year), `is_absolute` (the answer states an absolute date), `status` ∈ `exact | compatible | incompatible | unresolvable | not_a_date`, where `compatible` means the intervals overlap at the gold's granularity (for example "last week" vs "The week before 6 July 2023"), and `needs_absolute` (answer relative but gold absolute).
- **Never guess**: an ambiguous expression is `unresolvable`.
- Parsing of the session string `"8:18 pm on 6 July, 2023"` must be robust; 6 July 2023 was a Thursday.
- Prefer the standard library plus the existing parser; **ask me before adding a dependency** (for example `dateutil` or `dateparser`).
- This is a diagnostic cross-check next to the judge, not a replacement for the strict scorer; it is also reported against the judge score (for example, how often a `compatible` relative answer receives score ≥ 4).
Tests (session date 6 July 2023): "Yesterday" vs gold "5 July 2023" → `exact`; "last week" vs "The week before 6 July 2023" → `compatible`; "Last Friday" → 30 June 2023; "2 days ago" → 4 July 2023; "last year" vs gold "2022" → `exact` at year granularity; "sometime soon" → `unresolvable`; a non-date answer to a date gold → `not_a_date`; a wrong month → `incompatible`; an absolute date stated → `is_absolute = true`.

## 3. Judged analysis (step 3) [spec]
`scripts/analyze_locomo_judged.py --root <run_root> [--root <run_root2> ...] --judge-dir <dir> [--strategies ...] [--out <dir>]` (CPU only; reads artifacts and judge files; writes **new** files `analysis_locomo_judged.txt`, `.json` and `questions_merged.csv`). It does not modify `scripts/analyze_locomo.py`.

**Scope control:** all strategy comparisons use only sessions that are complete (`EVALUATED`) for **every** compared strategy (list the excluded sessions). Print the Episodic importance rule from `config.json` (`_episodic_importance`) in the header and warn if runs mix rules.

**Sections:**
A. **Coverage and validity:** sessions and questions per strategy, excluded sessions, judge model and revision, parse-failure counts, skip counts by reason, format_ok and abstain rates.
B. **Correctness (headline = mean judge score, 0 to 5)**, with the rate of score ≥ 4 and the threshold-sensitivity table (≥ 3, ≥ 4, = 5); the **score distribution** (counts of 0, 1, 2, 3, 4, 5) per strategy and per category; mean over all questions and over answered questions; strict success, lenient success and content_hit alongside; Spearman correlation and a cross-table between strict F1 and the judge score; date questions: `fully_resolved` rate and `date_resolved` status distribution. Intervals: Wilson 95% CI for rates, a **window-level cluster bootstrap** (fixed seed) for means and rates; a conversation-level summary with a plain note that conversations are few. Also answered-precision (share with score ≥ 4 among answered) separately from the abstain rate.
C. **Paired comparison** between every pair of strategies: mean paired score difference with a window-level cluster-bootstrap CI and a Wilcoxon signed-rank test on the per-question scores; on the derived binary (score ≥ 4) and on strict success: both / only A / only B / neither with an exact sign test.
D. **Retrieval and evidence:** id-level recall, precision and MRR (from `evaluation.json`); for Episodic a three-way split: raw episode retrieved, covered only via a reflection's `source_turn_ids`, and content-level (`ctx_score`); mean `ctx_score` and `ctx_class` rates; mean answer score for each `ctx_class` (and P(score ≥ 4 | answerable), P(score ≥ 4 | not answerable)); retrieval noise (distractor count, context tokens, share of reflections among retrieved items); agreement between `ctx_supporting_ids` and the gold evidence ids. For MEM1: `ctx_score` on the `<IS>` state, plus deterministic gold-token recall in the state as a secondary check.
E. **Failure taxonomy per question** from the derived classes (answer_class × ctx_class × abstain × format): `correct_with_evidence`, `correct_without_evidence`, `evidence_present_wrong` (answer incorrect or partial, ctx answerable), `evidence_present_abstained`, `evidence_missing_abstained`, `evidence_missing_wrong` (hallucination), `format_failure`. Partial answers are reported as their own column, not folded in silently. Table by strategy and by category.
F. **Efficiency** from `timings.json`, `writes.json` and `strategy_specific`: ingest write time per turn (median and 95th percentile; for Episodic separate reflection turns), retrieval latency, generation latency, total per question, prompt and completion tokens, memory size (number of memories or state tokens), number of LLM calls per session. Print the caveat that RAG and Episodic ran on different GPUs in parallel, so absolute times are only approximately comparable.
G. **Strategy-specific:** Episodic: old-evidence coverage by evidence-age bucket (recent, middle, old thirds of the ingest sequence, same definition as `analyze_locomo.py`), importance mean and standard deviation, importance-vs-gold-evidence ranking (AUC from `writes.json` importance and evidence ids), reflection share. RAG: rank and score of the gold evidence turn. MEM1: format_ok, state tokens, stray tool calls, and (if available) gold-fact retention per ingest turn; "n/a: no run" otherwise.
H. **Disagreement review:** the top N (default 15) items where the judge and the strict scorer disagree most (for example judge ≥ 4 and strict failure, or judge ≤ 1 and strict success), and where `date_resolved` and the judge disagree, with question, gold, answer, scores and the judge reason.
Every table shows n next to every rate and mean.

## 4. Phased plan

### Phase 0: inspect (read-only)
Read `evaluator/locomo_metrics.py`, `evaluator/evaluator.py`, `evaluator/ama_judge.py` and `scripts/judge_ama.py` (reuse patterns where sensible), `scripts/analyze_locomo.py`, `scripts/rescore_locomo.py`, `llm/qwen_wrapper.py` (how 4-bit loading and generation are done; whether Llama models can reuse it or need a small separate loader), the MEM1 agent and an existing MEM1 run folder, the artifact schemas above, and the existing tests. Inspect `full_benchmark_runs/locomo__agents_full__20261201-212801/` read-only: confirm the layout, count sessions per strategy and how many are `EVALUATED`, and check `agent_run_sessions.json`. Run existing tests.
Report: exact field locations and names (correct my [repo] beliefs); where the MEM1 `<IS>` state and parsed answer live; how the answerer used 4-bit and batching; the Selene model card's recommended prompt format, scale convention and licence (read the card; tell me the licence text and whether the model is gated); which Python packages the Kaggle environment needs for the judge; whether `date_resolution` needs a new dependency. List unknowns and questions for me. Stop.

### Phase 1: judge module (no real model)
`evaluator/locomo_judge.py`, `evaluator/judge_prompts/` (two rubrics + few-shot), `configs/locomo_judge_cutoffs_v1.yaml`, item collection and adapters (RAG, Episodic, MEM1), prompt builders, parser with retry logic and integer-score validation, cache, shard logic, mock judge. Tests (`tests/test_locomo_judge.py`): item collection on a synthetic run, on the real-shaped fixture and with the three accepted root forms (run root, `raw/locomo`, single session folder); adapters for all three strategies (MEM1 from the fixture); prompts never contain strategy names or file paths; the parser handles clean JSON, text around JSON, truncated JSON, `"4/5"`, `3.5` (failure) and `6` (failure); parse failure is missing, not 0; resume skips cached keys; shard partition is a stable disjoint cover; context truncation drops lowest-ranked items first; prompt hash is stable and changes when a rubric changes; derived classes follow the cut-off file; the run folders are unchanged after a mock run; abstain and no-answer items skip call 1 but keep their skip reason.
**Acceptance:** tests pass; no existing file changed.

### Phase 2: date resolution
`evaluator/date_resolution.py` and `tests/test_date_resolution.py` with the cases in section 2. **Acceptance:** tests pass; no existing file changed; report any dependency need.

### Phase 3: judge script
`scripts/judge_locomo.py` with `--mock`, `--dry-run`, `--limit`, shards, calibration export and scoring (weighted kappa etc.); the Selene loader (4-bit, fp16 compute, chat template from the model card), kept import-light for Kaggle. Run `--dry-run` on the real run root and report item counts per strategy, prompt token statistics (mean, max), and the call count for all complete LoCoMo sessions. **Acceptance:** mock run on a sample session folder produces the output files; tests pass.

### Phase 4: judged analysis
`scripts/analyze_locomo_judged.py` per section 3, tested on a synthetic multi-session run with a mock judge and on the real sample folder; include a MEM1 fixture run so the MEM1 paths are exercised. **Acceptance:** all sections print, with "n/a: no run" where applicable; statistics functions (Wilson, cluster bootstrap, sign test, Wilcoxon, weighted kappa) have fixed-seed tests.

### Phase 5: real run (only after my approval)
1. Report an **estimate first**, measured on a 50-item timing test with the real judge (my rough expectation: about 4,400 calls for 1,111 questions × 2 strategies × 2 calls, which unbatched may take 1.5 to 3 hours on one T4 and roughly 0.5 to 1 hour with batching and two shards; correct this from the measurement). Also report the score histogram of this test (is the full 0 to 5 range used?). Wait for my OK.
2. Run on Kaggle, sharded across the two T4s; then merge.
3. I label the calibration sample (0 to 5); run `--score-calibration` and report agreement.
4. Run the analysis and write `docs/LOCOMO_JUDGED_ANALYSIS.md` (readable summary with the tables, sample sizes, judge model and revision, the calibration result, and limits). Do not choose conclusions to favour any strategy.

## 5. Definition of done
- Tests for judge, date resolution and analysis pass together with all existing tests; the run folders and existing results are untouched.
- The judge script is resumable, cached, sharded, blind, scores 0 to 5, and records model revision, prompt hashes and cut-off hash.
- MEM1 is supported by the adapters and analysis paths and tested on a fixture.
- After approval: judge output for RAG and Episodic on all complete LoCoMo sessions, a calibration agreement figure, and the judged analysis report exist in new folders.

## 6. Known risks
- Selene may not follow JSON reliably, and may compress its 0 to 5 scores into a narrow band; check the histogram early and report.
- Judge noise on relative dates; keep `fully_resolved` and `date_resolved` visible, never fold them into one score.
- A 4-bit 8B judge is not ground truth; the calibration step (weighted kappa, within-one agreement) measures how far to trust it.
- Cut-offs for derived classes are a choice; fixed in advance and tested for sensitivity.
- Episodic evidence via reflections can overstate id-level recall; section D separates it.
- Runs used `heuristic_v1` importance for Episodic; the analysis prints the rule so this stays visible.

## 7. Report format after every phase
1. Files read, created, changed. 2. Commands run and trimmed output. 3. Tests pass/fail. 4. Discrepancies between this prompt and the repo. 5. Decisions needed from me. 6. Proposed next phase.
