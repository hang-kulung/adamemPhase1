# Deliverable C — Prompt for GitHub Copilot (Agent mode, VS Code). Paste everything below the line.

Optional: also save `ADAMEM_HANDOVER_A_project_context.md` into the repo (e.g. `docs/ADAMEM_HANDOVER.md`) so you can read it; if it is not there, rely on the summary below.

---

You are continuing work on **AdaMem Phase 1**, a Python project in this repository: a comparative-evaluation environment for three agentic memory strategies (Flat RAG, Episodic memory with reflection, MEM1-style `<IS>` state consolidation) under one shared agent loop with a Qwen2.5 backbone. The runs also generate labelled datasets for three Phase 2 MLPs (Read Selector, Write-Back Router, Importance Scorer). **The repository is the source of truth.** The summary below was written by another assistant from a long conversation; treat it as a hypothesis to check, not as fact. Do not recreate things that already exist, do not refactor unrelated code, and follow the repo's existing conventions.

## Step 1 — Inspect before changing anything (read-only)
1. Map the repo (expected layout): `agents/{base.py,prompts.py,rag/agent.py,episodic/agent.py,mem1/agent.py}`, `benchmarks/{locomo.py,pilot_synthetic.py,locomo/data/locomo10.json}`, `comparison/compare.py`, `configs/*.yaml`, `db/index.py`, `evaluator/{evaluator.py,locomo_metrics.py}`, `labeling/*.py`, `llm/qwen_wrapper.py`, `logging_/artifact_writer.py`, `runner/experiment_runner.py`, `schema/task_session.py`, `tools/replay.py`, `scripts/{run_pilot,run_locomo,summarize_locomo,rescore_locomo,analyze_locomo}.py`, `tests/{test_locomo,test_runner_roles,test_scoring_v2}.py`, `LOCOMO_CHANGES.md`. Note anything missing or different.
2. Read these closely: `schema/task_session.py`, `runner/experiment_runner.py`, `agents/*/agent.py`, `agents/prompts.py`, `benchmarks/locomo.py`, `evaluator/locomo_metrics.py`, `evaluator/evaluator.py`, `comparison/compare.py`, `labeling/common.py` and the three labelers, `configs/phase1_locomo_dev.yaml`, `configs/phase1_locomo_15b.yaml`, `scripts/run_locomo.py`, `scripts/rescore_locomo.py`, `scripts/analyze_locomo.py`, and the tests.
3. Run (and report results of): `python tests/test_locomo.py`, `python tests/test_runner_roles.py`, `python tests/test_scoring_v2.py`, `python scripts/run_locomo.py --mock`. Do **not** start real-model runs (CPU, hours) without asking me. Confirm `locomo10.json` exists and `nltk` is importable. Check that `evaluation.json` details in any existing `experiments_locomo_*` folder contain `scoring_version: "v2_strict"` and report the `stemmer` value.
4. Look at any existing result folders (`experiments_locomo_dev/`, `experiments_locomo_15b/`, `datasets_locomo_*`) read-only: their `analysis_locomo.txt`, `summary_locomo.txt`, the datasets' `metadata.json`.

## What the project's benchmark integration (LoCoMo) is supposed to look like
- **Dataset:** snap-research/locomo `locomo10.json`; category ids 1 multi-hop, 2 temporal, 3 open-domain, 4 single-hop, 5 adversarial (excluded). Evidence ids `D{session}:{turn}` parsed with regex `D:?(\d+):(\d+)`.
- **Windows:** one session per window (`window_sessions: 1`), `min_questions: 3`, deterministic sampling `random.Random(window_seed).sample(sorted_ids, num_windows)`; `write_manifest` freezes the list in `<experiments_root>/locomo_window_manifest.json`. Sampling with a different `num_windows` is not a prefix of another.
- **Protocol:** `Turn.role`: `ingest` (agent.observe only, never scored), `query` (retrieve → generate → score, **no write-back**), `turn` (legacy retrieve→generate→write). `TaskSession.validate()` requires evidence ids to be earlier ingest turns. Ids: `D{s}_{t}`, `q{idx:04d}`, `locomo_conv-26_s06`; memory ids `rag_<turn_id>`, `epi_<turn_id>`, `refl_<turn_id>`, `is_state`.
- **Runner:** `run_phase1` loops session → seed → strategy with fresh `agent.reset()`; ingest hidden states (`llm.extract_hidden_state("", observation)`, manifest `source:"observation"`) are cached once per session; query hidden states use `source:"response"`. Per-run artifacts: `config, conversation, retrieval, writes, memory_state, tool_replay, timings, metrics, evaluation, status` JSON + `hidden_states/` + `memory_dump/`. There is no resume.
- **Scoring (`score_locomo(category_id, response, gold, success_f1=0.5, content_recall_min=0.7)`, `scoring_version v2_strict`):** official stemmed token F1 (raw as `f1_raw`); abstention ⇒ f1 0; date golds (category 1/2, parseable date, ≤8 tokens) need the same date **and** qualifier set; otherwise success iff F1 ≥ 0.5; diagnostics `content_hit`, `success_lenient`, `abstained`, `answer_tokens`, `date_anchor_ok`. `evaluate_turn` dispatches on `turn.metadata["metric"] == "locomo_f1"` with `metadata["category_id"]`.
- **Comparison:** `compare_strategies` ranks by `task_success_rate` then `answer_accuracy` (mean F1); exact ties → `"tie"`; FAILED runs excluded. Labelers read `task_success` and `answer_accuracy` from `evaluation.json`; splits by conversation (`group_id`).
- **Tools:** `rescore_locomo.py <root> [--datasets D] [--db P]` re-scores saved runs (backs up `*_v1.json`), rebuilds comparisons and datasets; `analyze_locomo.py <root> --focus rag episodic` gives coverage × reader skill, failure taxonomy, by-category, by-evidence-age, paired sign test and strengths/weaknesses for all strategies (for MEM1 "evidence available" = gold text in the `<IS>` state); `summarize_locomo.py <root> --datasets D`.
- **Configs:** `phase1_locomo_dev.yaml` (Qwen2.5-0.5B, cpu, float32, conv-26, 3 windows) and `phase1_locomo_15b.yaml` (1.5B, `conv_ids: null`, `num_windows: 20`, paths `*_15b`; the 15b config was probably edited locally to `strategies: [rag, episodic]` — check).

## Results the previous assistant believes were obtained (verify against the result folders if present)
- 1.5B, 20 windows (conv-41,43,47,48,49,50), 124 questions (98 single-hop, 21 temporal, 5 open-domain, 0 multi-hop), RAG vs Episodic only: strict success **0.39 vs 0.19**; paired only-RAG 32 / only-Episodic 8 / both 16 / neither 68 (sign test p ≈ 0.0002); evidence coverage 0.81 vs 0.44; correct-given-evidence 0.47 vs 0.39; evidence-age coverage (recent/middle/old): RAG 0.87/0.77/0.80, Episodic 0.95/0.46/0.04; abstain 0.05 vs 0.46. Read-MLP metadata: 82 labelled (68 RAG, 14 Episodic), 42 ties dropped.
- 0.5B (3 windows) was reader-limited; MEM1 produced mostly empty/junk `<IS>` states (`format_ok` 0.33–0.56 at 0.5B, 0.83 on one 1.5B window, still 0 success, ~48 s per ingest turn).
- **Suspected root cause:** in `agents/episodic/agent.py::retrieve`, `score = w["recency"]*rec + w["relevance"]*rel + w["importance"]*(imp/10.0)` with `rec = 1.0 - (max_idx - tidx)/(max_idx + 1)` (0..1), `rel` = raw dot product of embeddings (narrow spread), `imp` a constant placeholder. Components are not normalised, so recency dominates and Episodic behaves like "latest k". Confirm this in the actual code.

## Known issues / planned work (all unimplemented unless the repo proves otherwise)
- Episodic score normalisation (min-max per component over candidates, as in Generative Agents) — **ask me before implementing**; also an option to re-run one strategy on already-run windows without overwriting the per-window comparison files (currently `run_phase1` rewrites comparison JSON and there is no resume).
- **I have explicitly said NOT to implement, for now:** (1) a tie margin for the F1 tie-break in comparisons/Read labels and significance-gating of the auto strengths list in `analyze_locomo.py`; (2) a shared short-answer instruction in `agents/prompts.py`. Do not apply these unless I ask.
- MEM1: add state validation (reject empty/degenerate states such as "Updated Memory:"), investigate why success is 0 at 1.5B, plan a 4–5 window subset run via `benchmark.session_ids`.
- Read labels: ~half of the 82 labels come from F1 tie-breaks; labels are 83% RAG and contain no MEM1 rows. Placeholder features to backfill: `recency_bias, retrieval_confidence, proxy_reward` (Write also `highest_retrieval_weight`).
- Main-run window selection is undecided: the target was "150 windows", I measured 213 windows with ≥3 questions (categories 1–4) while an earlier note said 269 — reconcile; record `sha256sum benchmarks/locomo/data/locomo10.json`.
- Not started: 7B GPU run, multi-hop coverage (W>1 or another benchmark), a second benchmark (LongMemEval or tool-use), LLM-judge scoring, Phase 2 MLPs.
- `scripts/run_pilot.py` prints `c['rag']['task_success']`; the key is now `task_success_rate`.

## Rules for you
- **Keep MEM1 in every metric/tool you touch**, even though the current focus is Episodic vs RAG.
- Do not edit configs of runs that already exist; create a new config instead. Do not delete result folders. Keep raw artifacts as the source of truth; label generators must stay model-free.
- Do not rewrite agent logic per benchmark: a new benchmark = a loader + a metric (`metadata["metric"]` dispatch).
- Ask before expensive actions (real-model runs, long loops) and before any architectural change. Prefer small, reviewable diffs with tests.

## Deliverables of your first response (no code changes yet)
1. **Repository assessment:** structure, entry points, how a LoCoMo run flows end to end, test status, what you ran and the outputs.
2. **Documented vs actual:** a table of every claim above → confirmed / contradicted / not checkable, with file and line references.
3. **Discrepancies list:** broken references, missing files, config inconsistencies (e.g. `strategies` in `phase1_locomo_15b.yaml`, stale keys), differences in `llm/qwen_wrapper.py`, anything failing.
4. **Prioritised plan** for completing benchmark integration, with verification step for each item.
5. **Recommendation for the next coding task** (my expectation: Episodic score normalisation + a run-one-strategy option, verified by old-evidence coverage and a rerun of `scripts/analyze_locomo.py`).
Then stop and wait for my go-ahead unless the next task is small, unambiguous and does not touch anything in the "do not implement" list.
