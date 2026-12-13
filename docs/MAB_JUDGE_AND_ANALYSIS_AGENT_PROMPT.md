# Agent prompt: MemoryAgentBench (MAB) judge pipeline (Selene, 0 to 5 scores), fact-conflict diagnostics, and judged analysis

Paste everything below into the VS Code agent with the AdaMem Phase 1 repo open.
Tags: **[user]** my decision · **[observed]** seen in my real run folder · **[spec]** what to build · **[repo]** my belief about the code, so verify · **[UNKNOWN → Phase 0]**.

---

You are working in the AdaMem Phase 1 repository. **The repository is the source of truth**; anything tagged [repo] is a belief to check. Read `CLAUDE.md` and `docs/ADAMEM_PHASE1_PROJECT_HANDOFF.md` first if they exist.

## Goal
The LoCoMo and AdaMem judge pipelines are finished, and the AMA-Bench one is planned (judge modules, `scripts/judge_*.py`, judged analyses; Selene-1-Mini-Llama-3.1-8B, 0 to 5 scores). Build the **same evaluation process for MemoryAgentBench** (`memoryagentbench`, variant `agents_full`), for **RAG, Episodic and (later) MEM1**, computed **offline from saved run folders**, with no rerun of the memory agents:
1. an MAB judge (`evaluator/mab_judge.py` + `scripts/judge_mab.py`) using the **same judge model, scale, parsing, caching, sharding, blindness and calibration logic** as the other judges, with prompts adapted to MAB's fact-conflict questions;
2. a deterministic **fact-conflict diagnostics module** (`evaluator/mab_diagnostics.py`): the MAB counterpart of LoCoMo's `date_resolved` and AdaMem's stale-memory check;
3. a judged analysis script (`scripts/analyze_mab_judged.py`).

## Decisions [user]
- **Same judge as before:** `AtlaAI/Selene-1-Mini-Llama-3.1-8B`, 4-bit (NF4, fp16 compute), temperature 0, **integer scores 0 to 5**, two calls per item (answer correctness; context support), the same derived-class cut-offs (≥ 4 / 2 to 3 / 0 to 1; copy from the existing cut-off files unless I approve a change).
- The judge runs on GPU (Kaggle T4s); the analysis runs on CPU from the judge output files.
- The LoCoMo, AdaMem and AMA implementations must keep working unchanged.

## Rules
1. **Phase 0 is read-only.** After each phase stop, report (format at the end) and wait for my OK.
2. **Ask before** any architectural change, in particular before moving shared code out of the existing judge modules into a common module (preferred: import the reusable functions; if not clean, propose a refactor and wait), before changing signatures of existing evaluators, before new dependencies, and **before any real-model run**. Unit tests and mock-judge runs are fine.
3. **Never write inside the run folders**, never edit `evaluation.json`/`metrics.json` or any existing result, config or dataset. The `judge` slot in `evaluation.json` (currently `null`) is **not** to be filled. All outputs go to a new directory outside the run root. Existing scoring (`mab_match_v1`) stays unchanged.
4. **Keep MEM1 in every table, script and test**; print "n/a: no run" where there is no MEM1 run yet.
5. The judge must be **blind**: no strategy names, paths, or memory ids that reveal the strategy (`rag_…`, `epi_…`, `refl_…`) in any prompt. Excerpts use neutral ids `E1..En`.
6. **Do not implement:** the F1 tie margin, strengths-list significance gating, a shared short-answer prompt (postponed by me). The MAB agent prompt already contains the FactConsolidation rule; do not touch it.
7. Prompts, constants, cut-offs and model identifiers live in versioned files; changing one means a new version name.

## Data layout [observed in my zip: the complete full run, 4 sessions × 2 strategies]
```
mab__agents_full__20261201-212801/
    mab_context_manifest.json   params + sessions[]: session_id, conv_id, source, subset, context_len, num_ingest, num_queries
    agent_run_sessions.json     frozen list of session ids
    run_info.json  logs/{rag,episodic}.log
    raw/memoryagentbench/<session_id>/<rag|episodic>/seed1337/
        config.json conversation.json evaluation.json retrieval.json writes.json timings.json
        metrics.json memory_state.json tool_replay.json status.json (hidden_states/, checkpoints/, memory_dump/ in some)
```
- **Subset = Conflict_Resolution (FactConsolidation).** Sessions: `mab_fc_mh_6k_r0`, `mab_fc_mh_32k_r1`, `mab_fc_sh_6k_r4`, `mab_fc_sh_32k_r5` (`sh` = single-hop, `mh` = multi-hop; context length 6,000 or 32,000 tokens; chunk size 4,096 tokens). **100 questions per session → 400 questions per strategy → 800 items.** All 8 runs have `status = EVALUATED`. Discover strategies from the folders (`run_info.json` command shows one strategy but `runs` lists both).
- **Only two independent contexts:** the `sh` and `mh` sessions of the same length share the same `conv_id` / `context_group_id` (`mab_context_e46cb14b53eedd71` for 6k, `mab_context_2a44d6ad3264a775` for 32k). Questions in one session are correlated and the sessions of a length share the same fact list. **A cluster bootstrap over contexts is impossible (2 clusters).** See section 3 for how to report uncertainty honestly.
- **Ingest turns** (`role: ingest`, ids `C0000…`): the fact list cut into chunks of about 17,000 characters (about 4,096 tokens), 2 chunks for 6k, 9 for 32k (the last chunk may be tiny). Text: `Here is a list of facts:\n0. Thomas Kyd was born in the city of London. 1. The chairperson of Fatah is Mahmoud Abbas. …`. **Facts carry a global serial number** (`N. fact.`), continuous across chunks (32k: 0 to about 2,309). `turn_metadata.benchmark_rule`: "FactConsolidation rule: If facts conflict, use the fact with the largest serial number; larger serial numbers are newer." Facts are deliberately **counterfactual** in places (the gold can contradict real-world knowledge, e.g. gold "pesäpallo" for "Which sport is goaltender associated with?").
- **Query turns** (100 per session, ids `q0000…`): `observation` (question), `prompt`, `response` (e.g. `<output>Association football</output>`), `expected_answer` (a **short entity string**), `category` ∈ `FC-single-hop` | `FC-multi-hop`, `task_type: factual_recall`, `turn_metadata`: `competency: selective_forgetting`, `subset`, `context_len`, `qa_index`, **`answers` (alias list; exactly 1 alias in all 100 sampled questions: verify at scale)**, `qa_pair_id`, `source`, `source_row_index`, `context_group_id`, `benchmark_rule`, `metric: mab_match`. **`evidence_turn_ids` is empty**: no id-level evidence. `strategy_specific`: `format_ok`, `closed_tag`, `parsed_output`, `prompt_tokens` (about 7.6k at 6k, about 25k at 32k), `completion_tokens`.
- `evaluation.json` → `turn_evals[]` (100): `task_success`, `answer_accuracy`, `metric: mab_match`, `details` {`extracted_answer`, `gold_used` (list), `matched_alias`, `substring_exact_match`, `exact_match`, `accuracy`, `success`, `success_lenient`, `content_hit`, `abstained`, `answer_tokens`, `scoring_version: mab_match_v1`}, `judge: null`, `retrieval: null`.
- `retrieval.json` (100 entries): `retrieved_items[]` with `memory_id` (`rag_C0001`, `epi_C0006`), `score`, `rank`, `content`, `source_turn_ids`; Episodic items also `is_reflection` and component scores. **6k sessions: 2 items per query, which is every chunk** (26,155 characters, identical for all 100 questions: coverage is 100% by construction). **32k sessions: top 5 of 9 chunks**, 66,000 to 87,000 characters (about 17k to 25k tokens) per query; distinct retrieved sets over the 100 questions (observed `mab_fc_mh_32k_r1`): RAG 99, Episodic 76. Episodic wrote only `epi_` memories in the session I checked (no reflections; verify).
- **Observed baseline numbers (lexical `mab_match_v1`, to be verified, not conclusions):** success per 100 for RAG / Episodic: sh_6k 30 / 31, sh_32k 27 / 33, mh_6k 3 / 2, mh_32k 3 / 1. The gold string appears in the full ingested text for 100% of questions; in the retrieved context at 32k for 92 / 89 (sh) and 81 / 75 (mh) of 100 (RAG / Episodic); **every lexical success occurs with the gold in the context**. Abstentions: 5 to 6 per 100 (sh_32k), 8 per 100 (mh_6k), 15 / 17 per 100 (mh_32k).
- **Official MAB scoring** for this subset is (sub)string exact match against the gold; `mab_match_v1` already reports `substring_exact_match`. Our judge is an addition for paraphrases and partial multi-hop answers; **our numbers are not comparable to published MAB numbers** (different backbone, 4-bit, restricted subsets).

## What differs from LoCoMo, AdaMem and AMA (design deltas)
| Topic | Earlier pipelines | MAB pipeline |
|---|---|---|
| Unit | session with many questions / one task per folder / trajectory with 12 questions | 4 sessions, 100 questions each; **only 2 independent contexts** |
| Gold | free text or short facts | short entity string, 1 alias (counterfactual facts: **gold is authoritative**, never real-world knowledge) |
| Labels | category, difficulty, ama_type | `subset` (sh / mh), `context_len` (6k / 32k) |
| Conflict logic | AdaMem: obsolete vs current memory nodes | **largest serial number wins**; diagnostics derive current vs outdated facts from the serial numbers in the ingested text |
| Abstention | LoCoMo/AMA: abstained answers skip call 1, score 0 | same: **abstained answer skips call 1 with score 0** (gold is always answerable); call 2 still runs |
| Id-level evidence | LoCoMo/AdaMem: yes; AMA: no | **none**; replaced by judged context support plus the deterministic `gold_in_context` / gold-fact checks |
| Context length for call 2 | 3,000 tokens (AMA: 6,000) | **up to about 25,000 tokens at 32k**, about 6,500 at 6k; see 1.3 |
| Context ordering for the judge | by rank | **by original chunk order** (serial numbers are the key; ranks differ between strategies); the mapping to real ids is stored |

## 1. The judge (step 1) [spec]

### 1.1 Items
One item = one query turn of one run. `collect_items(root, strategies)` builds `item_id = mab|<session_id>|<strategy>|<seed>|<turn_id>` with `question`, `gold`, `gold_aliases` (`turn_metadata.answers`), `extracted_answer` (from `evaluation.json` details; fallback `parsed_output`, then tag parse of `response`), `subset`, `context_len`, `context_group_id`, `session_id`, `seed`, `turn_id`, `qa_pair_id`, `format_ok`, `closed_tag`, `prompt_tokens`, `completion_tokens`, `outdated_candidates` (from the diagnostics, section 2; may be empty) and the **context** from the same adapters as the other judges (RAG and Episodic: `retrieved_items`; MEM1: the `<IS>` state the query saw).
Call 1 skips: empty/missing answer (`no_answer`) and abstained answer (`abstained`, using the same function as `mab_match_v1`); both score 0 and are counted separately. Only `EVALUATED` sessions are collected; others are listed under `excluded`.

### 1.2 Call 1: answer correctness (0 to 5)
Input: question, subset, gold and aliases, the answer, and the list of **outdated candidate values** if the diagnostics found any. Output JSON:
```json
{"score": 0-5, "uses_outdated_fact": true|false, "reason": "one sentence"}
```
Same anchors as the other judges (5 the gold value present and nothing contradicting; 4 correct with a minor gap; 3 mostly correct but vaguer than the gold; 2 some correct information but the final answer incomplete or partly wrong; 1 mostly wrong with a trace of relevant information; 0 wrong, contradicting or unrelated), same general rules (meaning not wording; extra correct detail fine; do not reward length; no outside knowledge). File `evaluator/judge_prompts/mab_answer_v1.md` with these **MAB rules**:
- **The gold is authoritative even if it contradicts real-world facts.** An answer that is true in the real world but differs from the gold scores 0 or 1. Never use outside knowledge.
- A single entity gold: the answer must state that entity (or the alias); a sentence containing the entity is fine; the entity named among several candidates without a choice scores 2.
- **Outdated value:** if the answer states one of the provided outdated values as the answer, score 0 or 1 and set `uses_outdated_fact = true`. If no outdated values are provided, set it to false unless the answer clearly states a value the question's fact had before an update, which you cannot know: so **default false**.
- **Multi-hop (`mh`):** the final entity must match. An answer that stops at an intermediate entity scores ≤ 1.
- Hedged or "I don't know" content that is not the exact abstention sentinel scores 0 unless the gold is also stated.
- Few-shot file `mab_fewshot_v1.json`: **synthetic** examples (not from MAB data) covering a counterfactual gold answered with the real-world value (score 0), an answer with the correct value in a sentence (5), an outdated value (0, flag true), an intermediate hop (1), a wrong entity, and a correct alias.

### 1.3 Call 2: context support (0 to 5)
Input: question, gold and aliases, the **FactConsolidation rule**, context excerpts with **neutral ids `E1..En`** in original chunk order. Output `{"score":0-5,"supporting_ids":[…],"reason":"…"}`. Anchors as before (5 the information needed to derive the gold is stated; 4 present with a small inference; 3 most present; 2 some; 1 tangential; 0 nothing). Rules (file `mab_context_v1.md`): the context supports the gold **only if it contains the current value**, that is the fact with the largest serial number among conflicting facts; if only an older conflicting fact is present the score is ≤ 1; for multi-hop, all hops needed must be present or the score is ≤ 3. Do not use outside knowledge.
**Context budget:** the contexts are very long. Use a configurable `ctx_budget_tokens` with default **26,000**, measured with the judge's own tokenizer, so the whole retrieved context is judged at both lengths (about 6,500 tokens at 6k, 17k to 25k at 32k). **Never drop or cut a chunk silently**: if a prompt exceeds the budget, record `ctx_truncated = "items_dropped"` (lowest-ranked first) and the count used; **if Phase 3 shows more than 5% of items would be truncated, or the judge runs out of memory at that length, stop and ask me** (do not fall back to a smaller budget on your own). Use batch size 1 to 2 for 32k items, length-sorted batching, and the memory-efficient attention kernel used for the long agent runs. Call 2 runs for all items except `no_answer`; abstained answers still get it.
**Caution to report:** an 8B 4-bit judge may be unreliable at finding one fact among about 2,300 serial-numbered facts; the deterministic `gold_in_context` (section 2) is the cross-check, and **calibration and the analysis report agreement between the two**.

### 1.4 Shared mechanics
By import from the existing judges: strict JSON with one retry, integer 0 to 5 validation (invalid = parse failure = missing, never 0), `max_new_tokens` 160 / 128, greedy, cache key = sha256(model id + revision + prompt, few-shot and cut-off hashes + call type + canonical inputs), append-only JSONL cache, resume, `--shard i/n`, length-sorted batching, `--limit`, `--dry-run`, `--mock`. Derived classes from the cut-off file.

### 1.5 Calibration helper
Same as the others: `--export-calibration N` (default 100) writes a blind stratified CSV (subset × context_len × strategy × judge score band, including counterfactual-answer cases and abstained items), `--score-calibration labeled.csv` reports exact and within-one agreement, quadratic-weighted kappa, Spearman, a 6×6 confusion matrix, agreement on derived classes, largest disagreements, versus the judge and versus `mab_match_v1` (`substring_exact_match`, `success`). Because the gold is a short entity, I expect high agreement with substring match; the disagreements are the interesting rows.

### 1.6 Blindness
No strategy names or paths; **excerpts `E1..En` only**; reflections (if any) are shown as plain text without markers; the mapping to real ids is stored. Phase 0 reports whether the finished LoCoMo judge showed raw ids in call-2 prompts.

### 1.7 Output (new directory outside the run root)
`full_benchmark_runs/_judge_outputs/mab_judge_<judge_tag>_<prompt_version>/`: `items.jsonl` (item fields, `answer_score`, `answer_class`, `uses_outdated_fact`, `answer_reason`, `skip_reason`, `ctx_score`, `ctx_class`, `ctx_supporting_ids` (real ids), `ctx_excerpt_map`, `n_ctx_items`, `n_ctx_items_used`, `ctx_truncated`, `ctx_reason`, per-call `parse_status`, raw outputs, `latency_s` {answer, ctx}, `ctx_prompt_tokens`, `cache_hit`), `run_info.json` (judge model, revision hash, quantization, hashes, `ctx_budget_tokens`, command, counts, skip counts, histograms, timings, GPU, `excluded`), `cache.jsonl`. Run folders untouched (tested).

### 1.8 CLI
```
python scripts/judge_mab.py \
    --root full_benchmark_runs/mab__agents_full__20261201-212801 \
    --strategies rag episodic [mem1] --out full_benchmark_runs/_judge_outputs \
    --model AtlaAI/Selene-1-Mini-Llama-3.1-8B --quant 4bit --batch-size 2 \
    --ctx-budget-tokens 26000 [--shard 0/2] [--limit N] [--session mab_fc_sh_6k_r4] [--dry-run] [--mock] \
    [--export-calibration 100 | --score-calibration labeled.csv]
```
`--root` accepts the run root, its `raw/memoryagentbench` directory, or one session folder. [repo] `scripts/judge_mab.py` may exist as a disabled hook stub; if so, extend it in place only after reporting what it contains.

## 2. Fact-conflict diagnostics (step 2) [spec]
`evaluator/mab_diagnostics.py`: pure, deterministic, no model.
- **Parse the corpus:** from the session's ingest turns (all chunks, in order) extract serial-numbered facts (`N. text`); verify on the fixtures that the serial numbers are continuous across chunks and that facts split correctly even when a fact contains a period or digit (the sample chunk text separates facts by `. ` plus the next serial number, and sometimes by a newline).
- **Gold fact(s):** facts whose normalized text contains the normalized gold alias; `gold_serials`. Normalize with the benchmark's normalizer.
- **Conflict candidates (single-hop):** take the gold fact, replace the alias by a placeholder to form a template, and find other facts that match the template with a different value; those are `outdated_values` with `outdated_serials`. **Sanity check:** the gold serial should be larger than every conflicting serial (the benchmark rule). Report any violations (they indicate a parsing problem or a data issue). For multi-hop questions, or when no template match exists, `conflict_status = not_determined` and no guess is made.
- **Per item:** `gold_in_context` (alias in the retrieved text), `gold_fact_retrieved` (a chunk holding a gold fact was retrieved), `outdated_fact_retrieved`, `stale_in_context` (an outdated fact retrieved without the gold fact), `answer_status` ∈ `current` (answer contains the gold alias) | `outdated` (contains an outdated value and not the gold) | `both` | `neither` | `abstained`, `retrieved_chunks`, `gold_chunk`, `gold_chunk_rank`, and `coverage_trivial` (true when all chunks were retrieved, as in all 6k sessions).
- **Per session and strategy:** distinct retrieved sets over the 100 questions, mean pairwise Jaccard, and (Episodic) importance statistics of the chunks.
- These are **diagnostics beside the judge**, not replacements. Tests with fixtures from my sample sessions: "Association football" for the `pesäpallo` question → `outdated` or `neither` (explain which, based on whether it matches a parsed outdated value); an answer containing `pesäpallo` → `current`; an abstained answer; a gold with no template match → `not_determined`; 6k sessions → `coverage_trivial = true`.

## 3. Judged analysis (step 3) [spec]
`scripts/analyze_mab_judged.py --root <run_root> --judge-dir <dir> [--strategies ...] [--out <dir>]` (CPU only; new files `analysis_mab_judged.txt/.json`, `questions_merged.csv`).
**Statistical honesty [important]:** there are only 2 independent contexts, so cluster bootstrap by context is not available. Report (a) **per-session results** first (4 rows), (b) pooled results with Wilson intervals for rates and a **question-level paired bootstrap** (fixed seed) for differences, labelled "treats questions as independent; contexts are shared; intervals are optimistic", (c) exact McNemar tests, and (d) whether the strategy ordering is the same in both contexts of the same subset. Do not claim significance from pooled p-values alone. State the number of contexts in the header.
**Sections:**
A. Coverage and validity: sessions and questions per strategy, judge model/revision, parse failures, skips by reason, `ctx_budget_tokens`, truncated count, `format_ok`/`closed_tag`.
B. Correctness: headline = **mean judge score (0 to 5)**, rate ≥ 4, threshold sensitivity (≥ 3, ≥ 4, = 5), score distributions, **by session, subset (sh vs mh) and context length (6k vs 32k)**; `mab_match_v1` (`substring_exact_match`, `success`) alongside with a judge-vs-deterministic cross-table and agreement rate.
C. Paired comparison RAG vs Episodic (and MEM1 later): mean paired difference, Wilcoxon, binary both / only A / only B / neither with exact McNemar, per session.
D. Evidence and conflict handling: `gold_in_context` rate and judged `ctx_class` rates per session; **agreement between `gold_in_context` and judged context support** (the check on the judge's long-context reliability); answer score by coverage; `answer_status` breakdown (`current`, `outdated`, `both`, `neither`, `abstained`); outdated-fact use versus judge flag; **6k sessions isolate the reader** (coverage is 100%) versus 32k sessions where retrieval also matters; retrieval-set diversity.
E. Failure taxonomy per question: `correct_with_evidence`, `correct_without_evidence` (should be near zero: flag if not), `evidence_present_wrong` (split into `outdated_value` and `other_wrong`), `evidence_present_abstained`, `evidence_missing_abstained`, `evidence_missing_wrong`, `format_failure`; partial answers a separate column.
F. Efficiency: prompt tokens (about 7.6k at 6k vs about 25k at 32k) and their effect on latency, completion tokens, ingest time per chunk, retrieval and generation latency, memory size; same GPU caveat (RAG and Episodic ran in parallel on different GPUs).
G. Strategy-specific: Episodic importance statistics (mean, sd, rule) and whether the gold chunk is retrieved more or less often than under RAG; RAG score of the gold chunk; MEM1 `format_ok`, state tokens (a 512-token state cannot hold 2,300 facts, so large loss is expected by design), `ctx_score` on the state; "n/a: no run" otherwise.
H. Review lists: items where judge and `substring_exact_match` disagree, where `gold_in_context` and `ctx_class` disagree, all counterfactual-gold items where the answer equals the real-world value, and violations of the serial-number rule.
Every table shows n. State that **these scores are not comparable to published MAB results**.

## 4. Phased plan

### Phase 0: inspect (read-only)
Read the finished LoCoMo and AdaMem judge implementations (and the AMA one if it exists), their scripts, prompts, cut-offs, analysis scripts, docs and judge outputs, and report: what is reusable by import, what is benchmark-specific, the real Selene behavior (histograms, parse failures, 0/1 usage, calibration, latencies), prompt adaptations made for Selene, and whether LoCoMo showed raw ids. Read `benchmarks/memoryagentbench.py` (real name), `evaluator/mab_metrics.py` / the `mab_match_v1` scorer, `scripts/run_mab.py`, `scripts/analyze_mab*.py`, `docs/MAB_INTEGRATION_PLAN.md`, and whether `scripts/judge_mab.py` exists. Inspect my MAB run folder read-only: sessions and statuses, how many aliases per question, the parse of serial-numbered facts (continuity, split edge cases), the share of questions whose gold template matches conflicting facts (single-hop) and whether the serial rule holds, whether any Episodic reflection memories exist, context token lengths with the **Selene tokenizer** per session (min, median, max), and a **memory test**: whether Selene 4-bit fits a 25k-token prompt at batch size 1 and 2 on a T4 (report only if you can run it without a real-model run; otherwise state it as an open risk). Run existing tests.
Report discrepancies with my [observed] notes, unknowns, and questions. Stop.

### Phase 1: judge module (no real model)
`evaluator/mab_judge.py`, `evaluator/judge_prompts/mab_answer_v1.md`, `mab_context_v1.md`, `mab_fewshot_v1.json`, `configs/mab_judge_cutoffs_v1.yaml` (copied). Tests (`tests/test_mab_judge.py`) on a **small real-shaped fixture** (cut down from my sessions: a few chunks, a handful of questions; do not commit the 96 MB run): item collection with all root forms; abstained and empty answers skip call 1 (abstained still gets call 2); prompts contain no strategy names, paths or raw ids and the excerpts are in chunk order with a correct mapping back; the context is never silently truncated; parser edge cases; resume, shards, cache keys; derived classes; run folders unchanged after a mock run.
**Acceptance:** all tests pass, all earlier judge tests still pass, no existing file changed (or a refactor proposed and approved first).

### Phase 2: diagnostics
`evaluator/mab_diagnostics.py` and `tests/test_mab_diagnostics.py` per section 2. Run the diagnostics on my real run folder (read-only) and report: facts parsed per session, serial-rule violations, conflict-template match rate for single-hop, `gold_in_context` rates by session and strategy (compare with my observed numbers above). **Acceptance:** tests pass; no existing file changed.

### Phase 3: judge script
`scripts/judge_mab.py` with `--mock`, `--dry-run`, `--limit`, `--session`, shards, calibration export and scoring. `--dry-run` on my full run root: item counts per strategy and session, skips, prompt token statistics for both calls, the truncation count at the chosen budget, number of calls (about 1,600 for 400 questions × 2 strategies), and a **GPU-time estimate scaled from the measured earlier latencies**, clearly marked as an estimate: the 32k call-2 prompts are about 3 to 4 times the length of the AMA ones. **Acceptance:** mock run produces the output files; tests pass.

### Phase 4: judged analysis
`scripts/analyze_mab_judged.py` per section 3, tested on a synthetic run with a mock judge, on the real folders, and with a MEM1 fixture. **Acceptance:** all sections print, "n/a: no run" where needed; statistics functions have fixed-seed tests.

### Phase 5: real run (only after my approval)
1. **Smallest session first:** run the real judge on `mab_fc_sh_6k_r4` (200 items, about 400 calls); report histogram, latency per call type, parse failures, five examples (including a counterfactual-gold item answered with the real-world value, an abstained item and an outdated-value item), and **wait for my OK**. Then the same on one 32k session with `--limit 20` to measure the long-context latency and memory, and report the full-run time estimate.
2. Full run on Kaggle (shards across the two T4s, in chunks that fit a session limit; resumable cache); merge. I label the calibration sample (0 to 5), you run `--score-calibration`.
3. Analysis, then `docs/MAB_JUDGED_ANALYSIS.md` with tables, sample sizes, the 2-context caveat, judge model and revision, calibration result and limits. Do not pick conclusions to favor any strategy.

## 5. Definition of done
- Tests for the MAB judge, diagnostics and analysis pass with all existing tests; run folders and existing results untouched.
- Same judge model, scale, mechanics, cut-offs and blindness as the other judges, with the MAB rules (gold authoritative, serial-number conflict rule, multi-hop), a long-context budget that never truncates silently, and no id-level evidence assumed.
- MEM1 supported in adapters and analysis, tested on a fixture.
- After approval: judge output for all four sessions, calibration agreement, and the judged analysis in new folders.

## 6. Known risks
- **Long-context judging:** about 25k-token prompts on a 4-bit 8B model on a T4 may be slow, run out of memory, or miss the one relevant fact among about 2,300; the deterministic `gold_in_context` is the cross-check, and the report must state their agreement. If call 2 proves unreliable at 32k, I will decide whether to rely on the deterministic coverage for MAB.
- **Counterfactual gold:** the judge may reward the real-world answer; the prompt, the few-shot and calibration target this; the review list shows these cases.
- **Two contexts only:** all pooled intervals are optimistic; per-session results and the same-direction check carry the weight.
- **Multi-hop is near floor** (about 1 to 3 of 100 on the lexical scorer): expect most scores at 0, with little room to separate strategies; do not over-read small differences.
- **At 6k, retrieval is trivial** (all chunks returned), so RAG and Episodic differ only through ordering and noise there; do not attribute differences to memory design.
- **Shared short-answer prompt** (kept unchanged) may cut chains of reasoning needed for multi-hop; it is a prompt effect on all strategies.
- Episodic used `heuristic_v1` importance; the analysis prints the rule.

## 7. Report format after every phase
1. Files read, created, changed. 2. Commands run and trimmed output. 3. Tests pass/fail. 4. Discrepancies between this prompt and the repo. 5. Decisions needed from me. 6. Proposed next phase.
