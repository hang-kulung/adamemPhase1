# ADAMEM Phase 1 — Complete Project Context (Deliverable A, master reference)

Written 2026-11-21 from the full conversation. Status labels used throughout:
**[V]** implemented and verified (tests passed or the user ran it and pasted output) ·
**[I]** implemented, not verified · **[P]** discussed/planned, NOT implemented · **[K]** known issue.
Anything not stated in the conversation is listed in section 8 instead of being guessed.

---------------------------------------------------------------------------------------------------

## 0. PRIORITY SECTION — BENCHMARK INTEGRATION (LoCoMo)

### 0.1 Objective and reasons
- Replace the synthetic/mock pilot benchmark with real benchmarks, **one at a time, starting with LoCoMo** (snap-research/locomo, file `locomo10.json`).
- Purpose: compare three memory structures (Flat RAG, Episodic with Reflection, MEM1-style consolidation) under a shared agent loop with a Qwen2.5 backbone, and generate labelled data for the Phase 2 MLPs (Read Selector, Write-Back Router, Importance Scorer).
- User's standing instruction: **pilot scale first, environment must work; scale later** ("REMEMBER THIS POINT: Right now I just want to set up environment that will work").
- The pasted plan (written with another AI) takes precedence over the proposal PDF where they differ.

### 0.2 LoCoMo dataset facts (measured on the real file in the sandbox)
- 10 conversations, 272 sessions, 5,882 turns, 1,986 QA pairs.
- Category ids (verified against the data and the official scorer; secondary sources disagree): **1 multi-hop, 2 temporal, 3 open-domain, 4 single-hop, 5 adversarial**.
- Evidence strings look like `D{session}:{turn}` with malformed variants; parsed with regex `D:?(\d+):(\d+)`.
- Windowing with W=1 session gives 272 windows and 1,203 covered questions, but multi-hop coverage is only 12/282 (multi-hop evidence spans sessions). The 20-window sample used in the main 1.5B run contains **0 multi-hop** questions.
- Download (from `LOCOMO_CHANGES.md`; the sandbox's WebFetch could not reach GitHub, curl to raw.githubusercontent.com worked):
  ```bash
  mkdir -p benchmarks/locomo/data
  curl -L -o benchmarks/locomo/data/locomo10.json https://raw.githubusercontent.com/snap-research/locomo/main/data/locomo10.json
  sha256sum benchmarks/locomo/data/locomo10.json     # record this; I never recorded it
  ```
  Check the dataset licence before redistributing.

### 0.3 Decisions (the user chose "go with your recommendations" for all four)
1. **Single-session windows** (`window_sessions: 1`). Planned main run: "150 windows". (See section 8 on the window count.)
2. **Ingest/query protocol, no write-back on query turns.**
3. **Hidden states for ingest turns** = utterance hidden states, `extract_hidden_state("", observation)`, tagged `source: "observation"` in the manifest.
4. **Adversarial (category 5) questions excluded** (`categories: [1,2,3,4]`).
Also: seed handling = session → seed → strategy with a fresh `reset()` per run (my recommendation, accepted earlier).

### 0.4 Technical design
**Turn roles** (`schema/task_session.py`, `Turn.role`):
- `ingest`: agent only observes (`agent.observe(turn)`), memory write only, never scored.
- `query`: retrieve → generate → score. **No write-back.**
- `turn` (legacy): old retrieve → generate → write loop (kept for the synthetic pilot).
`Turn` also has `category`, `scored`, `write_after`, properties `is_scored` / `writes_after`; `TaskSession.validate()` rejects sessions whose query evidence ids do not point to earlier ingest turns.

**Ids:** ingest turn ids `D{s}_{t}` (e.g. `D6_15`), query ids `q{qa_index:04d}` (e.g. `q0020`), session ids `locomo_conv-26_s06`. Memory ids: `rag_<turn_id>`, `epi_<turn_id>`, `refl_<turn_id>`, MEM1 uses `is_state`.

**Execution / data flow (per window):**
```
load_locomo() -> TaskSession (ingest turns then query turns)
run_phase1(): for session -> for seed -> for strategy in [rag, episodic, mem1]:
    run_single(): agent.reset()
      ingest turn : hidden state (cached once per session, strategy-independent) ; agent.observe(turn) -> writes
      query turn  : agent.retrieve -> prompt (agents/prompts.query_prompt) -> llm.generate -> evaluate_turn
                    -> retrieval metrics vs gold evidence ids -> hidden state of the response (source "response")
    writes raw artifacts, then metrics.json = _aggregate(...)
  compare_strategies() -> processed/locomo/<session>__seed<seed>__comparison.json
build_index() -> SQLite ; labelers -> datasets_*/{read_mlp,write_mlp,importance_scorer}
```
**Hidden states:** separate teacher-forced forward pass, mean-pooled over response tokens. `hidden_dim` is read from the model config: Qwen2.5-0.5B = 896 (observed in datasets metadata), 1.5B = 1536 (assumed from the config, dataset metadata for 1.5B not inspected), 7B probably 3584 (not 4096 as in the proposal) — unverified.

**Raw artifacts are the source of truth**; SQLite is only an index. Per run directory `<root>/raw/<benchmark>/<session>/<strategy>/seed<seed>/`:
`config.json, conversation.json, retrieval.json, writes.json, memory_state.json, tool_replay.json, timings.json, metrics.json, evaluation.json, status.json, memory_dump/, hidden_states/*.npy + manifest.json`. Label generators make no model calls.

**Scoring** (`evaluator/locomo_metrics.py`):
- Official-style LoCoMo F1: normalisation (drop commas, lowercase, strip punctuation, remove a/an/the/and), Porter stemming via `nltk` (`pip install nltk`; without it tokens are not stemmed), category 1 = mean over comma-split gold parts of best part F1, category 3 uses only gold text before the first `;`, category 5 = contains "no information available"/"not mentioned".
- `extract_answer` strips `<IS>…</IS>` blocks and takes `<answer>…</answer>` if present, otherwise the full response.
- **v2 strict scoring (`scoring_version: "v2_strict"`)**, added after the first 0.5B run showed token-overlap on dates inflated success:
  - abstention (regex `_ABSTAIN`) ⇒ `f1 = 0` (raw F1 kept as `f1_raw`);
  - date gold (`_is_date_gold`: category 1 or 2, gold parses to a date, ≤ 8 tokens): success = every gold date found in the answer AND identical qualifier set (`before/after/week/weekend/ago/last/next/since/until/around/approximately/about`); `date_anchor_ok` = date right, qualifier wrong;
  - otherwise success = stemmed F1 ≥ `success_f1` (0.5);
  - diagnostics: `content_hit` (token recall of gold ≥ 0.7, verbosity-tolerant; for date gold = anchor date correct), `success_lenient` (old F1≥0.5 rule), `abstained`, `answer_tokens`, `gold_tokens`.
- Signature: `score_locomo(category_id, response, gold, success_f1=0.5, content_recall_min=0.7)`.
- `evaluator/evaluator.py::evaluate_turn(session, turn, response, llm, params)` dispatches on `turn.metadata["metric"]` (`"locomo_f1"` → score_locomo; legacy exact-match; LLM judge when `requirements` in metadata). Question turns carry `metadata={"metric":"locomo_f1","category_id":<int>}`.

**Comparison rule** (`comparison/compare.py::compare_strategies(session_id, results)`): success rate first, mean F1 as tie-break; exact ties reported as `"tie"` with `tied` list; FAILED runs excluded (`failed_runs`).

**Label datasets** (`labeling/*`):
- Read MLP: per query turn; label = strategy with best (task_success, score); exact ties excluded from `train.csv` (listed separately); a session-level file also exists; 12 feature names: `task_type_factual, task_type_planning, task_type_tool_use, query_length_norm, turn_number_norm, time_reference, tool_keyword, planning_keyword, recency_bias, retrieval_confidence, topic_drift, proxy_reward`; placeholders to backfill: `recency_bias, retrieval_confidence, proxy_reward`.
- Write-Back MLP (RAG and Episodic memories only): `USED_CORRECTLY`, `RETRIEVED_BUT_ANSWER_WRONG` → `train.csv`; `NOT_USED` → `not_used.csv`; `WRONG_STORE` not observable in Phase 1 (stores never coexist). Gold-evidence columns come from the benchmark annotations. Placeholder features also include `highest_retrieval_weight`.
- Importance Scorer: rows are raw RAG/Episodic memories (reflections skipped); `label` = v1 rule (retrieved later and used correctly → 8, retrieved → 5, never → 3); `label_evidence_v1` = 8 if gold evidence else 3; hidden state linked via manifest with `hidden_state_source` ("observation" or "response").
- Splits by `group_id` = conversation id (`assign_splits`, fractions 0.6/0.2/0.2, seed 1337).
- All labelers read `task_success` / `answer_accuracy` from `evaluation.json`, so re-scoring + regenerating changes labels.
- `memory_lineage(run)` in `labeling/common.py` derives write → later-retrieval → later-correct lineage from conversation order.

### 0.5 Config (`configs/phase1_locomo_dev.yaml`, and `phase1_locomo_15b.yaml` created by the user with sed)
Blocks: `experiment, model{hf_name, backbone, generation_backend, device, dtype, quantization, temperature, max_new_tokens}, strategies, embedding{BAAI/bge-small-en-v1.5, dim 384}, rag{top_k:5}, episodic{reflection_interval_turns:5, retrieval_weights{recency .34, relevance .33, importance .33}, top_k:5, reflection_max_new_tokens:120}, mem1{is_state_max_tokens:512, max_new_tokens:320, checkpoint:"base"}, tool_mode{replay,strict}, benchmark{name, data_path, window_sessions:1, categories:[1,2,3,4], conv_ids, num_windows, min_questions:3, window_seed:1337, session_ids}, evaluation{primary_metric task_success_rate, tie_breaker mean_accuracy, success_f1:0.5}, pilot{seeds:[1337]}, logging, paths{experiments_root, datasets_root, db_path}, versions`.
Dev config: Qwen/Qwen2.5-0.5B-Instruct, cpu, float32, max_new_tokens 48, `conv_ids:["conv-26"]`, `num_windows:3`.
15b config edits (commands the user ran, verified in the pasted diff):
```bash
cp configs/phase1_locomo_dev.yaml configs/phase1_locomo_15b.yaml
sed -i -e 's#Qwen/Qwen2.5-0.5B-Instruct#Qwen/Qwen2.5-1.5B-Instruct#' \
       -e 's#backbone: "Qwen2.5-0.5B-Instruct"#backbone: "Qwen2.5-1.5B-Instruct"#' \
       -e 's#conv_ids: \["conv-26"\]#conv_ids: null#' \
       -e 's#num_windows: 3 #num_windows: 20#' \
       -e 's#locomo_dev#locomo_15b#g' configs/phase1_locomo_15b.yaml
```
The full 20-window run only shows rag and episodic, so the user must have set `strategies: [rag, episodic]` locally; that edit was not pasted ([I]).
Window selection (`benchmarks/locomo.py::load_locomo`): build all windows → keep `num_queries >= min_questions` → explicit `session_ids` or `random.Random(seed).sample(sorted_ids, num_windows)`. **The sample for a different `num_windows` is not a prefix of another**, so wipe output dirs between a smoke run and the real run. `write_manifest` writes `<experiments_root>/locomo_window_manifest.json` on every run (overwritten).

### 0.6 Commands
```bash
pip install nltk
python tests/test_locomo.py && python tests/test_runner_roles.py && python tests/test_scoring_v2.py
python scripts/run_locomo.py --mock                       # plumbing test, no downloads
python scripts/run_locomo.py                              # dev config, Qwen2.5-0.5B on CPU
python scripts/run_locomo.py --config configs/phase1_locomo_15b.yaml --num-windows 1   # smoke
rm -rf experiments_locomo_15b datasets_locomo_15b db/experiments_locomo_15b.sqlite
nohup python scripts/run_locomo.py --config configs/phase1_locomo_15b.yaml > run_15b.log 2>&1 &
ls experiments_locomo_15b/processed/locomo/ | wc -l       # progress (a comparison file per finished window)
python scripts/rescore_locomo.py <root> --datasets <datasets_root> [--db <sqlite>]   # re-score old runs, no model calls
python scripts/analyze_locomo.py <root> --focus rag episodic    # writes analysis_locomo.txt/.json, analysis_questions.csv
python scripts/summarize_locomo.py <root> --datasets <datasets_root>   # writes summary_locomo.txt
```
`run_locomo.py` args: `--config`, `--mock`, `--num-windows`. There is **no resume**: a crash means rerunning everything.

### 0.7 Analysis script semantics (`scripts/analyze_locomo.py`)
Every metric is computed for every strategy. "Evidence available": rag/episodic = at least one gold evidence turn among retrieved items' `source_turn_ids`; **mem1 = gold answer text present in its `<IS>` state** (no per-turn retrieval). Sections: coverage, headline (strict success with Wilson CI, strict F1, lenient success, inflation, content-hit, abstain, answer tokens), coverage × reader skill, 6-class failure taxonomy (`CORRECT, FORMAT_ONLY, ABSTAIN_EVIDENCE_PRESENT/MISSING, WRONG_EVIDENCE_PRESENT/MISSING`), by category, by evidence age (recent/middle/old terciles of distance), paired comparison (both/only-A/only-B/neither + exact sign test + mean F1 diff), automatic strengths/weaknesses, disagreement list.

### 0.8 Results obtained (all produced by the user's local runs; pasted outputs)
**A. Qwen2.5-0.5B, 3 windows (conv-26 s06/s12/s18), 21 questions.**
- Original lenient scoring: success rag 0.20/0.00/0.08, episodic 0.60/0.00/0.15, mem1 0.00. MEM1 `format_ok` 0.56/0.38/0.33; MEM1 states were empty or junk ("Updated Memory:", chat replies); base model sometimes refused.
- After strict rescoring (user ran rescore): s06 rag 0.00/0.22 episodic 0.20/0.56; s12 rag 0.00/0.06 episodic 0.00/0.02; s18 rag 0.00/0.18 episodic 0.00/0.13; mem1 0 everywhere. Overall strict: rag 0/21, episodic 1/21, lenient inflation 0.10 / 0.19. Reader was the floor (RAG correct-given-evidence 0 of 19).
- Read-MLP labels then: 15 labelled / 6 ties; Write 55 used / 78 not-used; Importance 122 rows (tiers 0–5: 105, 6–8: 17, 9–10: 0), `hidden_state_dim` 896.

**B. Qwen2.5-1.5B smoke (1 window, conv-48_s19, 10 questions).** rag 0.80/0.62 (recall 0.85, 129 s), episodic 0.30/0.26 (recall 0.50, 178 s), mem1 0.00/0.00 (`format_ok` 0.83, **1,145 s**). One Episodic "success" is a token-F1 false positive ("Turn-based games" vs "video games", F1 0.50).

**C. Qwen2.5-1.5B main run: 20 windows, 6 conversations (conv-41,43,47,48,49,50), 124 questions (98 single-hop, 21 temporal, 5 open-domain, 0 multi-hop), strategies rag + episodic (MEM1 NOT run).**

| | RAG | Episodic |
|---|---|---|
| strict success [95% CI] | 0.39 [0.31–0.47] | 0.19 [0.13–0.27] |
| strict F1 / content-hit | 0.40 / 0.42 | 0.20 / 0.21 |
| lenient success (inflation) | 0.40 (0.01) | 0.19 (0.00) |
| abstain rate / answer tokens | 0.05 / 8.0 | 0.46 / 5.3 |
| evidence available / retrieval recall / MRR | 0.81 / 0.78 / 0.61 | 0.44 / 0.41 / 0.12 |
| P(correct given evidence) | 0.47 (n=101) | 0.39 (n=54) |
| taxonomy CORRECT / FORMAT_ONLY / ABSTAIN-present / ABSTAIN-missing / WRONG-present / WRONG-missing | .39/.09/.01/.04/.34/.14 | .19/.04/.03/.43/.19/.11 |
| single-hop / temporal / open-domain success | .47 / .10 / .00 | .24 / .00 / .00 |
| by evidence age, success / coverage: recent (n=38) | .39 / .87 | .39 / .95 |
| middle (n=35) | .46 / .77 | .20 / .46 |
| old (n=51) | .33 / .80 | **.04 / .04** |

Paired: both 16, only-RAG 32, only-Episodic 8, neither 68, sign test p ≈ 0.0002, mean F1 diff +0.205 (RAG). Date questions: exact RAG 0.06, Episodic 0.00; right-date-wrong-qualifier 0.00 for both. Window level (computed from the printed per-window rates, approximate): RAG won 13 windows, Episodic 4, 3 ties on success; window-bootstrap 95% CI of the success difference ≈ +0.09 … +0.30. RAG ≥ Episodic in all six conversations.
Read-MLP metadata for this run: 82 labelled (68 rag / 14 episodic), 42 exact ties dropped, 20 session examples. Derived: only 40 of the 82 labels come from a real success difference (the 32+8 discordant pairs); the other 42 were decided by small F1 differences.

**Interpretation established:** the RAG–Episodic gap is almost entirely retrieval coverage (0.81 vs 0.44), not reader skill. Episodic retrieves recent evidence as well as RAG but nearly never old evidence.
**Root cause identified by reading `agents/episodic/agent.py` (sandbox copy)**:
```python
rec = 1.0 - (max_idx - tidx) / (max_idx + 1)          # linear 0..1 over the window
rel = float(np.dot(qvec, np.frombuffer(blob, dtype=np.float32)))   # raw cosine, narrow spread
score = w["recency"] * rec + w["relevance"] * rel + w["importance"] * (imp / 10.0)  # imp = constant placeholder
```
Components are not normalised, importance is constant, so recency dominates ranking ⇒ behaves like "latest k". The original Generative Agents design min-max-normalises each component. **Not fixed.** Consequence: "RAG beats Episodic" is currently true of this implementation, not necessarily of episodic memory; fix before reporting as a finding.

### 0.9 Benchmark integration status

| # | Class | Items |
|---|---|---|
| 1 | **Implemented and verified** | LoCoMo loader (tests on the real file, sandbox); evidence parsing; official-style scorer + v2 strict scorer (tests pass in sandbox and `test_scoring_v2.py` passed locally); ingest/query runner protocol with MockBackend (tests); `run_locomo.py` end to end: mock (sandbox), real 0.5B (user), 1.5B smoke and 20-window run (user); `rescore_locomo.py` and `analyze_locomo.py` ran locally; `summarize_locomo.py` ran locally; comparison ties/failed-run handling (tests); datasets are generated on real runs (counts seen) |
| 2 | **Implemented, not verified** | Write-MLP / Importance CSV contents for the 1.5B run (only Read metadata inspected); hidden-state `.npy` files and dim 1536 for 1.5B; `build_index` SQLite on real runs (`--db` path of rescore never exercised by the user); whether `nltk` is installed locally (check `"stemmer"` field in `evaluation.json` details); labelers verified only on stub data + the 0.5B/1.5B counts; MEM1 behaviour beyond one window at 1.5B |
| 3 | **Discussed / planned, not implemented** | Episodic score normalisation; tie margin for F1 tie-break; significance gating of the auto strengths list; shared short-answer prompt; MEM1 degenerate-state validation; "run one strategy on existing windows without clobbering comparison files"; MEM1 run on a subset (≈4–5 windows) at 1.5B; 150-window main run + frozen window list + selection rule; 7B run on GPU; W>1 windows for multi-hop; second benchmark (LongMemEval or a tool-use benchmark; turn-wise-evaluation benchmarks handled by `metadata["metric"]` dispatch, not built); LLM-judge scoring; backfilling placeholder features; MEM1 SFT checkpoint |
| 4 | **Known issues** | see section 5 |
| 5 | **Pending work** | see section 6 |

---------------------------------------------------------------------------------------------------

## 1. PROJECT OVERVIEW
- **Name:** AdaMem. Major project; midterm defence report (`main.pdf`) and proposal (`ADAMEM_PROPOSAL_REPORT.pdf`) exist. A methodology section for the midterm report and a methodology/implementation/results report (`adamem_phase1_report.docx`) were written earlier **using fabricated results as the user asked** — real results now exist and the report has not been updated. A pipeline figure (`pipeline_figure.png/.svg`) was produced.
- **Problem:** which agentic memory structure helps an LLM agent, and when. Phase 1 = comparative evaluation environment + label generation; Phase 2 = three MLPs (Read Selector, Write-Back Router, Importance Scorer) trained on those labels.
- **Strategies:** (1) Flat RAG — FAISS/numpy flat index, `BAAI/bge-small-en-v1.5` embeddings, top-k cosine retrieval (`top_k` 5); (2) Episodic memory with reflection — SQLite episode stream, recency/relevance/importance scoring, reflection every 5 turns; (3) MEM1-style consolidation — a single `<IS>` working-state string rewritten by the LLM on each ingest turn (base Qwen + prompt; SFT adapter planned).
- **Stack:** Python, PyTorch/Transformers (Qwen2.5 Instruct), sentence-transformers (BGE), FAISS, SQLite, numpy, PyYAML, nltk. Mock backend (`--mock`) for plumbing tests.
- **Environment:** user's laptop Lenovo IdeaPad L3 15ITL6, i5-1135G7, 12 GB RAM, Intel Iris Xe, **no NVIDIA GPU**, Kubuntu 26.04; local repo `~/Downloads/Major/adamem_phase1`, venv named `adamem`. 0.5B/1.5B run locally (float32, CPU); 7B planned on a Kaggle T4 or cloud GPU (BitsAndBytes 4-bit needs CUDA).
- **My sandbox copy** (`/home/claude/adamem`) was rebuilt by me; the user's local repo is the real one. Zips delivered: `adamem_phase1_scaffold.zip`, `adamem_locomo_update.zip`, `adamem_strict_scoring_update.zip`.

### Repository structure (from files discussed; verify locally)
```
agents/{base.py, prompts.py, rag/agent.py, episodic/agent.py, mem1/agent.py}
benchmarks/{locomo.py, pilot_synthetic.py, locomo/data/locomo10.json}
comparison/compare.py          configs/{phase1_dev.yaml, phase1_locomo_dev.yaml, phase1_locomo_15b.yaml}
db/index.py                    evaluator/{evaluator.py, locomo_metrics.py}
labeling/{common.py, read_mlp_labels.py, write_mlp_labels.py, importance_labels.py}
llm/qwen_wrapper.py            logging_/artifact_writer.py
runner/experiment_runner.py    schema/task_session.py     tools/replay.py
scripts/{run_pilot.py, run_locomo.py, summarize_locomo.py, rescore_locomo.py, analyze_locomo.py}
tests/{test_locomo.py, test_runner_roles.py, test_scoring_v2.py}     LOCOMO_CHANGES.md
experiments_locomo_dev/ datasets_locomo_dev/ experiments_locomo_15b/ datasets_locomo_15b/ db/
```

## 2. CONVERSATION HISTORY AND DECISIONS (chronological)
1. User shared the proposal PDF (context only), then a plan written with another AI; asked for comments. I flagged gaps (compute feasibility, hidden-state extraction for Qwen, seed handling, config additions, judge). User decisions: plan > proposal; pilot first and scale later; hidden-state extraction via a separate teacher-forced pass (confirmed possible for Qwen); seed order session → seed → strategy; my config additions accepted; simple local judge for now.
2. I built the scaffold (verified with mock backend, tests), user extracted it and ran the mock pilot. Then produced the report, the midterm methodology section, and the pipeline figure (only figure #1 requested).
3. Real Qwen: user asked about running 7B on the laptop (no — use 0.5B/1.5B locally, 7B later on GPU; things to watch when switching: hidden size, dtype, chat-template, quantisation, timing). Step-by-step wiring of Qwen2.5-0.5B on CPU, then FAISS + BGE install and inspection of the stored index.
4. Walkthroughs of the RAG, Episodic and MEM1 agents. MEM1 stored refusals as state → diagnosed as a 0.5B-model limitation plus a pipeline gap; fixed: failed parse keeps the previous state and logs `format_ok`; prompt rewritten with an "(empty)" placeholder and an example.
5. Also fixed earlier: tool replay never invoked (found via empty `tool_replay.json`), Python `hash()` made the hash-embedder non-deterministic (sha256 now), ties silently went to RAG (now `"tie"`), episodic `_turns_of` order, `"turn" in dir()` in the failure handler.
6. LoCoMo research + plan → user accepted my recommendations for the four decisions (0.3). I confirmed `benchmarks/` is where LoCoMo lives and that agent logic only gained an `observe()` path (plus prompt/ids/state export). I implemented the LoCoMo update (`adamem_locomo_update.zip`, 13 replaced + new files).
7. User ran 0.5B on 3 windows → I wrote `summarize_locomo.py` → analysis: MEM1 0, Episodic "beat" RAG only via lenient date-overlap successes → user asked to focus on **Episodic vs RAG**, stricter scoring and better metrics, **"keep MEM1 in consideration — implement every new metric for MEM1 too"** → v2 scoring, `rescore_locomo.py`, `analyze_locomo.py`, `test_scoring_v2.py` (`adamem_strict_scoring_update.zip`).
8. I proposed (1) significance-gating the auto strengths list and a tie margin, (2) a shared short-answer prompt; **user: "lets NOT FIX 1 and 2 for now"** and asked to rerun with 1.5B and more windows. Smoke test, then the 20-window run (rag + episodic only, because MEM1 would take hours). Interpreted results; found the Episodic normalisation root cause. **User then asked for this handover.** User has not yet approved the Episodic fix.
9. Rejected/avoided: using MEM1 in the big run (≈48 s per ingest turn at 1.5B, est. 6–7 h for 20 windows; my first estimate of "+3 h" was wrong); bf16 on CPU (slower); trusting lenient F1≥0.5 for dates; trusting per-window "winner" labels when both strategies score 0.

## 3. CURRENT IMPLEMENTATION STATUS

| Component | Status | Files | Description | Remaining work |
|---|---|---|---|---|
| Canonical schema | [V] | `schema/task_session.py` | TaskSession/Turn with roles, validate() | none known |
| Runner | [V] | `runner/experiment_runner.py` | role branching, per-question evals, hidden-state cache, `_aggregate` (+ v2 diagnostics `success_lenient_rate, content_hit_rate, abstain_rate, mean_answer_tokens, scoring_version`), failure logging | no resume; no "run one strategy on existing windows" |
| RAG agent | [V] | `agents/rag/agent.py` | BGE/hash embedder, flat index, observe/retrieve/export_state | — |
| Episodic agent | [V] functional / [K] scoring | `agents/episodic/agent.py` | SQLite episodes, reflection | **normalise score components**; importance is a constant placeholder |
| MEM1 agent | [V] runs / [K] quality | `agents/mem1/agent.py` | `<IS>` rewrite per ingest turn, format_ok | state validation; test at 1.5B/7B; slow |
| LoCoMo loader | [V] | `benchmarks/locomo.py` | windows, evidence parsing, manifest | freeze 150-window list; W>1 for multi-hop |
| Scoring v2 | [V] | `evaluator/locomo_metrics.py`, `evaluator/evaluator.py` | strict scorer + diagnostics | F1 false positives on 2-token golds; LLM judge later |
| Comparison | [V] | `comparison/compare.py` | rate then F1, ties, failed excluded | tie margin ([P]) |
| Labelers | [V] on stub, [I] on real | `labeling/*.py` | Read/Write/Importance datasets | inspect 1.5B CSVs; class imbalance; F1-decided labels; no MEM1 rows |
| Analysis tooling | [V] | `scripts/summarize_locomo.py, rescore_locomo.py, analyze_locomo.py` | see 0.7 | gate strengths list on significance |
| Qwen wrapper | [V] (user's version) | `llm/qwen_wrapper.py` | generate, extract_hidden_state, hidden_dim from config | not modified by me; compare locally |
| Tool replay | [V] | `tools/replay.py` | ToolReplayer | unchanged |
| Synthetic pilot | [V] | `benchmarks/pilot_synthetic.py`, `scripts/run_pilot.py`, `configs/phase1_dev.yaml` | legacy 'turn' role | `run_pilot.py` prints `c['rag']['task_success']`, key is now `task_success_rate` |
| Reports | [I] | docx report, midterm methodology | contain fabricated results | update with real results |
| Phase 2 MLPs | [P] | — | not started | after labels are trustworthy |

## 4. FILES AND CODE CONTEXT (confirmed = delivered in a zip and run by the user unless noted)
- `schema/task_session.py` — `TaskSession(session_id, benchmark, task_type, reward_type, turns, metadata=..., tool_replays=...)`, `Turn(turn_id, task_type, observation, expected_answer=None, ground_truth_evidence_turn_ids=[...], role="turn"|"ingest"|"query", category=None, scored, write_after, metadata={}, available_tool_calls=[...])`, `ToolReplayRecord`. Positional order taken from the tests; verify locally. **Confirmed.**
- `agents/base.py` — `MemoryAgent` with `reset/retrieve/write/generate` plus `observe(turn) -> (writes, generation|None)`.
- `agents/rag/agent.py` — `SimpleEmbedder(dim)` (sha256 hash), `BGEEmbedder`, `build_embedder(cfg)`, `RAGAgent(llm, embedder, top_k=5, max_new_tokens=…, temperature=…)`.
- `agents/episodic/agent.py` — `EpisodicAgent(llm, embedder, reflection_interval, retrieval_weights, top_k, max_new_tokens, temperature, reflection_max_new_tokens)`; `retrieve()` contains the score formula in 0.8; `_turns_of(ids)` returns source turns in chronological order.
- `agents/mem1/agent.py` — `MEM1Agent(llm, is_state_max_tokens, max_new_tokens, temperature)`.
- `agents/prompts.py` — `query_prompt(context_label, context, question)`: answer in a few words; say "No information available" if memory lacks the answer. (`_StrategyBiasedLLM` in tests relies on the prompt starting with "Answer the question" and containing "Memories:".)
- `runner/experiment_runner.py` — `run_single(session, strategy, seed, agent_builder, llm, experiments_root, config, config_hash, tool_strict=True, hs_cache=None)`, `run_phase1(sessions, seeds, strategies, agent_builder, llm, experiments_root, config, config_hash, tool_strict=True)`, `_aggregate`, `_mean_flag`.
- `evaluator/locomo_metrics.py` — `normalize_answer, f1_score, f1_multi, extract_answer, parse_dates, date_match, is_abstention, score_locomo`, `SCORING_VERSION`.
- `benchmarks/locomo.py` — `load_locomo(path, window_sessions=1, categories=(1,2,3,4), conv_ids=None, num_windows=None, min_questions=1, seed=1337, session_ids=None)`, `build_all_windows`, `build_window`, `parse_evidence`, `format_turn` ("[date] Speaker: text [shares an image: caption]"), `write_manifest`.
- `labeling/common.py` — `extract_features, FEATURE_NAMES, PLACEHOLDER_FEATURES, load_json, iter_runs, memory_lineage, assign_splits, write_csv, hidden_dim`; `labeling/{read_mlp_labels,write_mlp_labels,importance_labels}.py` — `generate_read_mlp_dataset(root, out)`, `generate_write_mlp_dataset(root, out, split_seed=1337)`, `generate_importance_dataset(root, out, split_seed=1337)`.
- `comparison/compare.py`, `logging_/artifact_writer.py` (optional retrieval entry, manifest `source`), `db/index.py::build_index(experiments_root, db_path)`.
- Scripts and tests as in 0.6. Tests: `test_locomo.py` (loader/scorer on the real file), `test_runner_roles.py` (legacy turns, ingest/query protocol, invalid session, ties, labelers on non-tied data), `test_scoring_v2.py` (strict cases from real 0.5B outputs, rescore+analyze on a synthetic run).
- `LOCOMO_CHANGES.md` — change notes and run steps. Files unchanged by me and kept by the user: `llm/qwen_wrapper.py`, `tools/replay.py`, `scripts/run_pilot.py`, `configs/phase1_dev.yaml`, `benchmarks/pilot_synthetic.py`.
- **Proposed, not applied:** Episodic min-max normalisation (sketch):
  ```python
  def _mm(xs): lo, hi = min(xs), max(xs); return [(x-lo)/(hi-lo) if hi > lo else 0.0 for x in xs]
  # normalise rec, rel, imp/10 across all candidate episodes, then combine with the weights
  ```

## 5. ERRORS, DEBUGGING, LESSONS
| Issue | Cause | Status |
|---|---|---|
| Tool replay never invoked | runner never called ToolReplayer (empty `tool_replay.json`) | fixed [V] |
| MEM1 state = refusal text | 0.5B base model refuses/ignores format; parse failure overwrote state | partly fixed [V]: keep previous state, log `format_ok`; prompt improved. Junk can still pass (`"Updated Memory:"`) [K] |
| Non-deterministic embedder | Python `hash()` | fixed (sha256) |
| Ties went to RAG | dict order | fixed: `"tie"` |
| Legacy test looked in seed1337 | test bug | fixed |
| Episodic `_turns_of` order | arbitrary | fixed |
| `"turn" in dir()` in failure handler | bug | fixed |
| GitHub WebFetch failed | not allowlisted in sandbox | worked around via curl raw.githubusercontent.com |
| Lenient date matches counted as success | token F1 ≥ 0.5 on dates | fixed by v2 |
| Abstention earned F1 0.40 ("no") | token overlap | fixed by v2 |
| `run_pilot.py` KeyError risk | key renamed to `task_success_rate` | **unfixed** (user's file) |
| My typo `--focus rag editorial` in a command | typo; the `||` fallback ran the right command | harmless |
| `summarize_locomo.py | head -20` truncated the MEM1 section | user error; full text in `summary_locomo.txt` | — |
**Outstanding [K]:** (a) Episodic recency dominance (0.8); (b) per-window winners and Read labels decided by F1 noise when success is tied (half of the 82 labels); (c) Read labels 83% RAG, no MEM1 → trivial majority baseline; (d) auto strengths list overclaims on tiny n (e.g. "best reader skill 0.14 vs 0.00" = 1/7 vs 0/19); (e) token F1 false positives on short golds; (f) temporal and open-domain ≈ 0 for both (reader limit at 1.5B); (g) no multi-hop in sample; (h) MEM1 very slow (≈48 s per ingest turn at 1.5B) and not yet useful; (i) identical seeds at temperature 0 give identical outputs; (j) top-k co-retrieval over-credits lineage labels; (k) no resume; (l) placeholder Read features.
**Lessons:** always verify scoring against real outputs before trusting a winner; inspect `retrieval.json` before blaming the reader; wipe output dirs when changing `num_windows`; zero-success windows make "winner" meaningless.

## 6. NEXT STEPS (prioritised)
**Immediate (benchmark integration):**
1. **Reconcile repo vs this document** (Copilot task, section C): run the three test files; confirm `evaluation.json` details contain `scoring_version: v2_strict` and `stemmer: nltk_porter`; diff local `llm/qwen_wrapper.py`, runner, agents against section 4.
2. **Get approval, then fix Episodic score normalisation** (`agents/episodic/agent.py::retrieve`); rerun only Episodic on the same 20 windows (needs a "run one strategy without clobbering comparisons" option — small change to `run_phase1`/`run_locomo.py`, or write to a new experiments root and merge). Verify: old-evidence coverage rises from 0.04; recent coverage does not collapse; then re-run `analyze_locomo.py`. Expected: smaller RAG–Episodic gap.
3. **Tie margin** in `compare_strategies` + Read-label generation (user said not to fix yet — ask).
4. **MEM1:** inspect `experiments_locomo_15b`-style MEM1 state/answers (the smoke run's `summary_locomo.txt`), add degenerate-state validation, then run MEM1 on 4–5 windows (~1.5–2 h) using `benchmark.session_ids` from the manifest; the analysis script pairs on shared questions.
5. **Inspect 1.5B datasets**: Write/Importance CSV counts, `hidden_state_dim` (expect 1536), class balance; decide how to handle imbalance (more strategies/benchmarks rather than resampling).
6. **Freeze the main-run window list and selection rule** (150 windows target; sandbox found 213 windows with ≥3 questions under categories 1–4 — reconcile with the earlier "269" figure) and record `sha256sum locomo10.json`.
**Later:** short-answer prompt shared by all strategies; significance gating in the strengths list; 7B run on GPU (check hidden_dim, dtype, quantisation); W>1 windows or another benchmark for multi-hop; second benchmark (LongMemEval or tool-use; ask user); LLM-judge for short-answer F1 false positives; backfill placeholder Read/Write features; update the report with real results; Phase 2 MLPs.

## 7. RULES AND PREFERENCES
- Plan > proposal. **Pilot first; "set up environment that will work"; scale later.**
- Take my recommendation when options are offered (user said so for all four LoCoMo decisions and the seed rule).
- **Keep MEM1 in every metric/tool even when not the focus** (user said twice); the current focus is Episodic vs RAG.
- **"Lets NOT FIX 1 and 2 for now"** (tie margin/significance gating, and shared short-answer prompt). Do not apply those or the Episodic fix without being asked.
- Step-by-step, file-referenced instructions; copy-paste commands; explain which files are replaced vs new; well-formatted, copy-paste-ready report sections.
- Do not edit configs after runs start; keep raw artifacts as source of truth; label generators must stay model-free.
- Ask before expensive or irreversible choices; do not rewrite the agent logic for each benchmark (loader + metric only).
- Results in the earlier docx were fabricated on request; real results should replace them.

## 8. UNCERTAINTIES / NEEDS LOCAL VERIFICATION
- Whether the user's local files equal what I delivered (they ran `test_scoring_v2.py` successfully, so runner + metrics are at least compatible). The user's `llm/qwen_wrapper.py` was never shown to me in this conversation's retained context.
- Window counts: "150 of 269" (earlier decision text) vs 213 windows with ≥3 questions (sandbox calculation, categories 1–4). The main-run selection rule is undecided.
- Which `strategies` list the 15b config holds locally; whether `nltk` is installed; `locomo10.json` checksum.
- 1.5B `hidden_state_dim` and 7B dim (3584 vs proposal's 4096).
- Details of the pasted plan and the proposal (Phase 2 MLP architectures, exact feature definitions, target metrics) are **not reproduced here** beyond what is listed; re-attach the plan, `ADAMEM_PROPOSAL_REPORT.pdf` and `main.pdf` in a new chat.
- Contents of `ties.csv` and the session-level Read file were described in earlier turns but not re-inspected; confirm file names in `datasets_*/read_mlp/`.
- Window-level win counts (13/4/3) were computed from rounded printed rates, not from `analysis_questions.csv`.
- Whether Episodic's old-evidence collapse persists after normalisation is a hypothesis.
