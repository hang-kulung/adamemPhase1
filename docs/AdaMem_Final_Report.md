# AdaMem Phase 1: Final Analysis and Implementation Report

**Project:** AdaMem Phase 1, a comparative memory harness for RAG, Episodic+Reflection, and MEM1
**Repository:** hang-kulung/adamemPhase1 (HEAD `e814f85`, working tree clean at time of writing)
**Sources merged in this document:**

- **[MTR]** `AdaMem_MidTerm_Report.docx` (mid-term report; format template for this document)
- **[MIR]** `REPORT_methodology_implementation.md` (MEM1 training and judging methodology report; primary source for MEM1 training and Haiku-judged results)
- **[REPO]** the repository as checked in, including `docs/PHASE1_METHODOLOGY_IMPLEMENTATION.md` and the judged-report documents under `docs/`

**Source precedence.** Where sources disagree, [MIR] is treated as primary for MEM1 training and for Haiku-judged results, as directed by the project owner. [REPO] is treated as primary for what the code does. Each conflict is flagged inline with the label **CONFLICT**.

**Status tags used throughout.**

- **[VERIFIED]**: checked against code, config, or a saved artifact in the repository.
- **[REPORTED]**: stated in [MTR] or [MIR] only; not reproducible from the repository.
- **[MOCK]**: mock-run output. Plumbing validation only; not performance evidence.
- **[INFORMATION REQUIRED]**: a placeholder left open in [MTR] or not resolvable from the sources.

---

## Abstract

AdaMem Phase 1 compares three memory strategies under one session/seed/strategy runner: Flat RAG, Episodic with periodic reflections, and MEM1, a single compact internal state that is rewritten after each observation. The strategies are evaluated on four benchmark adapters: LoCoMo, a custom AdaMem set (646 task episodes), MemoryAgentBench FactConsolidation, and AMA-Bench. Each strategy has an isolated store, and `reset()` returns each one to a clean state before every run.

Two judge configurations are documented. The repository's judged reports use Selene-1-Mini-Llama-3.1-8B, 4-bit, and the scripts default to it [REPO]. The MEM1 methodology report uses Claude Haiku 5.5 through the Claude CLI as the judge for its reported results [MIR]. On the AdaMem set, both configurations give the same ordering with a RAG–Episodic gap of about 13 percentage points. The MEM1 training account differs between [MTR] and [MIR], and this document follows [MIR].

All reported numbers are pilot-scale. Nothing in this document is leaderboard evidence. The repository contains no real judged MEM1 run that can be reproduced from its artifacts. Mock artifacts in the repository validate plumbing only.

**Keywords:** LLM agent memory, retrieval-augmented generation, episodic memory, reflection, MEM1 internal state, LoRA fine-tuning, LLM-as-judge, LoCoMo, MemoryAgentBench, AMA-Bench, reproducibility

---

## Table of Contents

1. Introduction
2. Literature Review
3. Requirements
4. Architecture and Methodology
5. Implementation
6. Results
7. Remaining Tasks and Known Limitations
8. Appendices
   - A. Configuration Reference
   - B. Source Conflict Register
   - C. Repository Artifact Inventory
   - D. Placeholder Register
9. References

---

## 1. Introduction

### 1.1 Problem

LLM agents that run across long, multi-session interactions need some form of persistent memory. Three designs are common. Retrieval over stored text (RAG) keeps every observation and retrieves the top-k at query time. Episodic memory groups observations into episodes and adds periodic reflections. MEM1 keeps a single compact internal state (IS) that the model rewrites after each observation, so there is no external store. Each design makes different trade-offs between recall, token cost, and fidelity. AdaMem Phase 1 measures these trade-offs under one harness, with the same sessions, seeds, and evaluation.

### 1.2 Objective

The Phase 1 objective, as stated in [MTR] Chapter 1 and realised in [REPO], is:

1. Run RAG, Episodic, and MEM1 through one canonical `TaskSession` / `Turn` contract.
2. Evaluate them on four benchmark adapters with each benchmark's own metric.
3. Produce model-free derived datasets (Read, Write-Back, and Importance) to support later work on adaptive memory selection.

Adaptive selection, the routing MLP, and heterogeneous or shared stores are out of scope for Phase 1 [REPO: `CLAUDE.md`, Project status]. The Read, Write-Back, and Importance datasets are inputs to that later work and are not used by any Phase 1 agent.

### 1.3 Scope of This Document

This document replaces the working draft [MTR] for the mid-term deliverable. It combines [MTR] Chapters 1–8, the methodology in [MIR], and the repository implementation, and records where the three disagree. It does not claim any result beyond what the sources support.

---

## 2. Literature Review

The mid-term review [MTR, Chapter 2 and references 1–25] covers:

- **Retrieval-augmented generation** for long-context QA, with dense retrievers such as BGE [MTR ref.]. The repository uses `bge-small-en-v1.5` (384-dimensional, normalized) for RAG retrieval [MIR §5; REPO: `agents/rag/`].
- **Episodic and reflective memory** in generative agents, where observations are scored for importance and periodically summarised into reflections [MTR Ch 2].
- **Internal-state memory.** MEM1 is the closest prior design: one compact state rewritten after each step [MTR Ch 2; MIR §1].
- **Benchmarks:** LoCoMo [MTR ref.], MemoryAgentBench [MTR ref.], AMA-Bench [MTR ref.], and the custom AdaMem set.
- **LLM-as-judge** evaluation, with known self-preference and calibration risks [MTR §6.2; MIR §8].

The literature review in [MTR] remains a summary. The full reference list is in Chapter 9.

---

## 3. Requirements

### 3.1 Functional Requirements

| ID | Requirement | Status | Evidence |
|---|---|---|---|
| FR-1 | Run RAG, Episodic, and MEM1 under one session/seed/strategy loop | Implemented | `runner/` [REPO] |
| FR-2 | Stores fully isolated; `reset()` before each run | Implemented | `CLAUDE.md` runner invariants [REPO] |
| FR-3 | Four benchmark adapters with native metrics | Implemented | `benchmarks/`, `evaluator/` [REPO] |
| FR-4 | Checkpoint and resume across contiguous complete turns | Implemented | `checkpoints/<turn_id>/complete.json` [REPO] |
| FR-5 | Raw artifacts are authoritative; SQLite and datasets are derived | Implemented | `logging_/`, `db/` [REPO] |
| FR-6 | Model-free label generation | Implemented | `labeling/` [REPO] |
| FR-7 | MEM1 `contract_v1_1` opt-in; `legacy_prompt` byte-identical default | Implemented | `configs/mem1_contract.yaml`, `agents/mem1/` [REPO] |
| FR-8 | Tuned MEM1 checkpoint loaded from registry | **Not done.** `mem1_tuned` is a placeholder | `configs/mem1_models.yaml` [REPO] |

### 3.2 Non-Functional Requirements

- **Reproducibility.** Stable IDs and no non-deterministic IDs in saved data (`D{s}_{t}`, `q{idx:04d}`, `rag_<turn_id>`, `epi_<turn_id>`, `refl_<turn_id>`, `is_state`) [REPO: `CLAUDE.md`, Stable IDs].
- **Hardware.** CPU float32 for the 0.5B and 1.5B development models. 7B runs were executed on Kaggle T4 GPUs [MIR §7; MTR §5].
- **Judge reproducibility.** Judge calls must be re-run from saved inputs without re-running agents. [REPO: `docs/PHASE1_METHODOLOGY_IMPLEMENTATION.md`]
- **Cost and time.** Kaggle GPU budget and run duration are reported in [MIR §7] but are not verifiable from the repository. **[INFORMATION REQUIRED]:** GPU platform and hours, cloud cost (see [MTR] placeholders).

---

## 4. Architecture and Methodology

### 4.1 Canonical Execution Model [REPO]

The contract is `TaskSession`, an ordered list of `Turn` objects. Turn roles are:

| Role | Agent calls | Scored? |
|---|---|---|
| `ingest` | `agent.observe(turn)`; no answer generated | No |
| `query` | `agent.retrieve(turn)` then `agent.generate(turn, context)`; no write-back | Normally |
| `turn` | Legacy `retrieve → generate → write` | Only if `scored` or ground truth indicates |

For non-ingest turns, `ToolReplayer` supplies only recorded tool calls and results. No live benchmark tool or external API is called [REPO: `tools/`, `CLAUDE.md`].

The runner loop is `session → seed → strategy`. Each strategy run starts with `reset()`. Evaluation is dispatched from `turn.metadata["metric"]`, so benchmark-specific logic lives in the loader and evaluator, not in agents [REPO: `CLAUDE.md`, Runner invariants].

### 4.2 Strategy Design

**Flat RAG** [REPO: `agents/rag/`; MIR §5.1; MTR §4]

- One memory per ingest observation.
- Embeddings: `bge-small-en-v1.5` in real runs, hash embeddings in mock runs.
- Retrieval: top-k by inner product on normalized vectors (k = 5 in the methodology configuration).
- Answerer: Qwen2.5-7B, own prompt, max 256 new tokens [MIR §5.1].
- **CONFLICT (precision).** [MIR §5.1] and [MTR] Appendix A state that the RAG answerer runs in 4-bit NF4. The judged-run config `configs/phase1_adamem_mem1_7b.yaml` sets `hf_name: Qwen/Qwen2.5-7B`, `dtype: fp16`, `quantization: none` [REPO]. The repository does not show which precision produced the reported RAG and Episodic numbers. **[INFORMATION REQUIRED].**

**Episodic with Reflection** [REPO: `agents/episodic/agent.py`; MIR §5.2; MTR §4]

- Episodes are stored with an importance score. Reflections are generated every 5 turns or episodes.
- Reflection token limit: `reflection_max_new_tokens` defaults to 200 in code (`agents/episodic/agent.py:35`). Judged-run configs set 120 (for example `configs/phase1_adamem_mem1_7b.yaml:29`). [MTR] Appendix A says 120 as well. The two values match between configs and [MTR], but the code default differs.
- Importance modes (`agents/episodic/agent.py:49–51`): `constant`, `none`, or `heuristic`. Default when the block is absent: `heuristic` (`agents/episodic/importance.py`, around lines 239–251).
- **Heuristic importance** [MIR §5.2]: a model-free 1–10 score built from numeric content (0.25), named entities (0.20), state cues (0.15), memory kind (0.10), and novelty (0.30). Min-max normalization is applied over candidates per question.
- **Constant importance** [REPO: `docs/PHASE1_METHODOLOGY_IMPLEMENTATION.md`]: 5.0 for episodes, 6.0 for reflections.
- **CONFLICT.** [MTR §5] describes the constant placeholder for early runs, and [MIR §5.2] describes the heuristic. The judged runs' mode is not recorded in the repository. **[INFORMATION REQUIRED]:** Importance mode per judged result set.

**MEM1** [REPO: `agents/mem1/`; MIR §2, §5.3; MTR §4.3]

- One internal state (IS) that is rewritten after ingest. Query-time generated state is discarded.
- Legacy mode is `legacy_prompt`, which is the default. Opt-in mode is `contract_v1_1`, configured by `configs/mem1_contract.yaml` and `configs/mem1_models*.yaml`, with prompts in `agents/mem1/prompts/`.
- Contract rules [REPO: `CLAUDE.md`; `configs/mem1_contract.yaml`]:
  - Ordered input sections: `<user>`, `<tools>`, `<context>`, `<IS>`, `<tool_result>`.
  - Each ingest or query continuation has exactly one `<IS>` and exactly one of `<tool_call>` or `<output>`.
  - Stray tool calls are logged and ignored, never executed.
  - In contract mode, answer extraction uses `<output>`.
- Contract tag rules belong in YAML and prompt files, not Python.
- **Ingest framing** [MIR §5.3]: the observation is passed as a host-written `read_observation` tool call and tool result, with a fixed `<user>` instruction ("Remember the facts in this conversation…"). This framing was chosen after a pilot, where the runaway-state rate fell from 30% to 1%.
  - **CONFLICT.** `read_observation` does not appear in the repository. The repository's contract puts LoCoMo and MAB observations in `context` and AMA observations in `tool_result` [REPO: `configs/mem1_contract.yaml`]. The judged-run framing is **[REPORTED]** only.
- **State budget.**
  - [REPO] `agents/mem1/agent.py:29` defaults `is_state_max_tokens` to 512. Line 60 truncates the state to the newest 512 **words** (`words[-self.is_state_max_tokens:]`), not tokens.
  - [MIR §5.3] describes a budget of about 1,000 tokens, with consolidation above 70%.
  - **CONFLICT.** The budget is 512 words in code and config, and about 1,000 tokens in [MIR]. [MTR] Appendix A gives 512 tokens.
- **Generation limits.** `max_new_tokens: 320` in `configs/phase1_adamem_mem1_7b.yaml` [REPO, matches [MTR] Appendix A]. [MIR §5.3] gives ingest 2,048 and query 2,560, which is a **CONFLICT**.
- **Runaway states** [MIR §4.3, §5.3]: about 9% of generated ingest steps overall. The rate is 3–5% when the previous state is ≤500 words and 25–36% when it is larger. Under greedy decoding, about 39% of memory-history steps show a runaway state. These are **[REPORTED]** only; the repository does not contain the per-step logs.

### 4.3 Benchmark Adapters [REPO]

| Benchmark | Loader | Runner | Metric (dispatch key) | Config |
|---|---|---|---|---|
| LoCoMo | `benchmarks/locomo.py` | `scripts/run_locomo.py` | `locomo_f1` (`evaluator/locomo_metrics.py`) | `configs/phase1_locomo_dev.yaml` |
| AdaMem (custom) | `benchmarks/adamem.py` | `scripts/run_adamem.py` | `adamem_hybrid` (`evaluator/adamem_metrics.py`) | `configs/phase1_adamem_dev.yaml`, `configs/phase1_adamem_main.yaml` |
| MemoryAgentBench | `benchmarks/memoryagentbench.py` | `scripts/run_mab.py` | `mab_match` (`evaluator/mab_metrics.py`) | `configs/phase1_mab_dev.yaml` |
| AMA-Bench | `benchmarks/ama_bench.py` | `scripts/run_ama.py` | `ama_match` (`evaluator/ama_metrics.py`) | `configs/phase1_ama_dev.yaml` |

- **LoCoMo.** Category 5 is excluded in the Phase 1 config. Scoring uses strict and lenient token-F1 as diagnostics [REPO: `CLAUDE.md`, LoCoMo].
- **AdaMem.** The source set has 646 independent task episodes from 50 sessions. The pilot configs select a five-session subset [REPO: `benchmarks/adamem/README.md`]. The judge uses the same Qwen backbone as the agent, which may bias the scores [REPO: `CLAUDE.md`].
- **MemoryAgentBench.** Dev subset is FactConsolidation / Conflict_Resolution. The upstream ingestion chunk size is 4,096 tokens. The nominal context length and the locally measured context length are not guaranteed to match [REPO: `CLAUDE.md`]. Judged dataset: 400 questions, four contexts of 100 [MIR §6].
- **AMA-Bench.** Tool traces are replayed. The saved smoke result uses a deterministic proxy metric, not an official separate-judge result [REPO: `CLAUDE.md`, AMA].

### 4.4 Judge Configuration

This is the largest methodological difference between the sources.

| Item | Repository [REPO] | Methodology report [MIR §8] | Mid-term report [MTR §6.2] |
|---|---|---|---|
| Judge model | Selene-1-Mini-Llama-3.1-8B (`AtlaAI/...`, rev `427792f1`) | Claude Haiku 5.5 (`claude-haiku-5-5`) via Claude Code CLI | Haiku; version **[INFORMATION REQUIRED]**. Selene used on AdaMem RAG/Episodic only |
| Precision | 4-bit NF4, temperature 0 | Not applicable (hosted) | Not stated |
| Reasoning | Not applicable | Medium effort, headless, 6 parallel calls | Not stated |
| Calls | Scripts: `scripts/judge_adamem.py`, `judge_locomo.py`, `judge_mab.py` | 14,368 calls, no failures | Not stated |
| Cutoffs | Correct ≥ 4; partial 2–3; context answerable ≥ 4 | Same | Same |
| Agreement check | QWK 0.83 (RAG) and 0.85 (Episodic) against labels [MTR] | 9/10 answer class; 9/10 context score (LoCoMo sample) [MIR] | Not stated |

The repository scripts default to Selene: `scripts/judge_adamem.py:36,195`, `scripts/judge_locomo.py:34,261`, and `scripts/judge_mab.py:46,444`. No Haiku string appears in the repository's evaluator or scripts [REPO]. **[VERIFIED]**

Per the project owner's direction, the repository's Selene judge is reported as implemented, and Haiku results are reported from [MIR] only. Each result below is labelled with its judge.

---

## 5. Implementation

### 5.1 Repository Layout [REPO]

```text
schema/               Canonical TaskSession and Turn types and validation
benchmarks/           LoCoMo, AdaMem, MAB, AMA, and synthetic loaders
agents/               Shared interface; rag/, episodic/, mem1/ implementations
llm/                  Qwen/mock backends and model registry/routing
runner/               Session → seed → strategy loop, checkpoints, resume, logging
logging_/             ArtifactWriter and raw JSON/NumPy artifacts
tools/                Recorded tool-call replay only
evaluator/            Metric dispatch; LoCoMo/AdaMem/MAB/AMA scorers
comparison/           Strategy comparison and winner logic
labeling/             Model-free read, write-back, and importance datasets
db/                   SQLite artifact indexes; derived, not the source of truth
scripts/              Benchmark runners, judges, analysis, rescore, preflight
configs/              Frozen dev/pilot configs; MEM1 contract and model registries
docs/                 Handoff, benchmark, setup, verification, and judged reports
tests/                Unit and integration tests
experiments_*/        Saved raw and processed runs (mock only in this repository)
datasets_*/           Generated datasets (none checked in at time of writing)
```

### 5.2 Implemented Components and Status

| Component | Status | Evidence |
|---|---|---|
| Canonical schema and validation | Implemented | `schema/` [REPO] |
| Four benchmark loaders | Implemented | `benchmarks/` [REPO] |
| RAG, Episodic, MEM1 agents | Implemented; legacy and contract MEM1 modes | `agents/` [REPO] |
| Episodic importance modes | Implemented: `constant`, `none`, `heuristic` | `agents/episodic/agent.py:49–68,146–181,216–277` [REPO] |
| MEM1 contract parser and validator | Implemented | `agents/mem1/` [REPO] |
| Runner with checkpoint and resume | Implemented | `runner/` [REPO] |
| Model-free labeling | Implemented | `labeling/` [REPO] |
| Analysis and rescoring scripts | Implemented | `scripts/analyze_*.py`, `scripts/rescore_locomo.py` [REPO] |
| Tuned MEM1 checkpoint | **Placeholder only** | `configs/mem1_models.yaml` (`REPLACE_WITH_MEM1_TUNED_ADAPTER_PATH_OR_HF_ID`) [REPO] |
| MEM1 SFT training script | **Not in repository** | No training script found [REPO]. Training is described in [MIR §3–4] only |

### 5.3 MEM1 Fine-Tuning (Training Account)

**CONFLICT: the two reports describe different training runs. This section follows [MIR] as primary.**

| Item | [MIR] (primary) | [MTR] Sec. 5.9 / App. D (superseded) |
|---|---|---|
| Base model | Qwen2.5-7B **base**, fp16, not quantized | Qwen2.5-7B-**Instruct**, QLoRA NF4 |
| Adapter | LoRA r=16, α=32, dropout 0.05 | LoRA r=16, α=32 |
| Data | ToolSandbox-derived trajectories (306 trajectories, 1,249 step rows); When2Call (450 rows); LongMemEval conversion (2,614 rows) | About 5,085 examples from ToolBench+ALFWorld |
| Train / val | 6,945 rows (tool rows ×3) / 421 | Not stated |
| Optimizer | AdamW, lr 1e-4, cosine, effective batch 8 | Effective batch 16 |
| Schedule | 1 epoch, 869 steps, max sequence 4,096, seed 42 | 2 epochs, 634 steps |
| Hardware | Kaggle 2×T4, naive model parallelism, 550 min | Kaggle T4 |
| Result | Final full val loss 0.435; teacher-forced val loss 0.520 → 0.353 | Loss 2.5 → 0.65–0.85 |

Known limits from [MIR §4]: runaway states under greedy decoding (about 39% of memory-history steps), and closed-loop LongMemEval accuracy of 26% on unseen questions, against 65% for the Haiku teacher and 7% for empty memory. The adapter is not in the repository, and the placeholder in `configs/mem1_models.yaml` has not been filled in.

**[INFORMATION REQUIRED]:** Whether the judged MEM1 run used the SFT adapter or the base model with the contract prompt. [MIR] and [MTR] disagree here, and the repository has no record.

### 5.4 Data Pipeline and Labels [REPO]

`labeling/` produces three model-free derived datasets. No model calls are made.

- **Read MLP labels.** Several features are placeholders. Many labels come from F1 ties. Tie-margin gating is off unless explicitly enabled [REPO: `CLAUDE.md`].
- **Write-Back MLP labels.** Labels are `USED_CORRECTLY`, `RETRIEVED_BUT_ANSWER_WRONG`, or `NOT_USED`. `WRONG_STORE` is unavailable because strategy stores never coexist. The retrieval-weight and confidence fields are placeholders [REPO: `docs/PHASE1_METHODOLOGY_IMPLEMENTATION.md`].
- **Importance labels.** RAG and Episodic source memories get 8 if retrieved later and used correctly, 5 if retrieved later but not used correctly, and 3 if never retrieved. Reflections and MEM1 records are excluded [REPO: `docs/PHASE1_METHODOLOGY_IMPLEMENTATION.md`].
- **Split.** No session-level split is implemented for the custom benchmark [REPO: `CLAUDE.md`].

**[INFORMATION REQUIRED]:** Whether the label datasets were regenerated after the final runs. No `datasets_*` directory is checked in [REPO].

### 5.5 Development Results at Small Scale [MTR §6.1]

These results were produced during development on the 0.5B and 1.5B models. They are not the final evaluation.

- **Qwen2.5-0.5B, LoCoMo:** RAG 0/21, Episodic 1/21, MEM1 0 (strict success). Too few successes to compare.
- **Qwen2.5-1.5B, 20-window LoCoMo (124 questions):** strict success RAG 0.39 vs Episodic 0.19. Retrieval coverage 0.81 vs 0.44.
- **Runtime:** MEM1 at 1.5B on CPU took about 48 s per ingest turn [MTR §6.1]. This was the main reason for moving 7B runs to GPU.

### 5.6 Tests and Tooling [REPO]

- `python -m pytest -q -p no:cacheprovider` collects **298 tests** in this repository at HEAD `e814f85` (collection only; not executed).
- **CONFLICT.** [MIR §10] reports "65 passed + 13 subtests". This was not re-run here, and the collection count differs. Treat the test pass count as **[REPORTED]** until re-run.
- Direct smoke commands from `CLAUDE.md` (`tests/test_locomo.py`, `tests/test_runner_roles.py`, `tests/test_scoring_v2.py`, `tests/test_mem1_contract.py`) remain the minimum check for their modules.

---

## 6. Results

**Judge key used in each table:** **[REPO-Selene]** = repository judged reports under `docs/` (Selene, 4-bit). **[MIR-Haiku]** = methodology report, Claude Haiku 5.5. **[MTR]** = mid-term report.

Results are pilot-scale. Abstention rates are reported with every table. Mock results are excluded from every table [MOCK: `experiments_*` and `outputs/` contain only mock runs].

### 6.1 AdaMem Custom Set (n = 646)

| Strategy | Judge correct (≥4) [MIR-Haiku] | Context answerable [MIR-Haiku] | Judge correct (≥4) [REPO-Selene] |
|---|---|---|---|
| Flat RAG | 43.3% | 65.8% | 44.7% (289/646), CI [40.9, 48.6] |
| Episodic | 29.7% | 33.4% | 31.7% (205/646), CI [28.3, 35.4] |
| MEM1 | 46.7% | 63.9% | Not in repository report |

- **RAG − Episodic gap:** 13.6 pp under Haiku [MIR-Haiku]; 13.0 pp under Selene, paired CI [+8.9, +17.2] [REPO-Selene; MTR §6.2 agrees on 13.0].
- **Retrieval, not reader.** Under Selene, RAG's context contains an answerable excerpt on 73.7% of fact tasks, against 45.3% for Episodic. When the context is answerable, both strategies answer correctly about 55% of the time (54.2% vs 56.3%) [REPO-Selene].
- **Multi-step reasoning** is near the floor for both (14.3% vs 13.6%). Answers are often one word where the gold is an explanation [REPO-Selene].
- **Abstention.** Episodic abstains more (15.8% vs 4.0% of fact answers contain an abstention phrase), and fabricates more on rejection tasks (20 vs 13 items scored 0) [REPO-Selene].
- **Exact match undercounts badly:** 7.9% / 6.8% deterministic vs 44.7% / 31.7% judged [REPO-Selene]. The judge is the metric to report; exact match is a diagnostic.
- **MEM1 is the highest Haiku-judged strategy on this set** (46.7%), but that is a single-judge result with an unverified judged-run framing (see §4.2).

**CONFLICT / caveat.** The judge for the custom set is the same Qwen backbone as the agent under [REPO] [REPO: `CLAUDE.md`]. [MIR] uses Haiku, which is a different family. Self-preference bias is possible in the Selene results and cannot be ruled out in either set.

### 6.2 LoCoMo (n = 1,111)

| Strategy | Judge correct (≥4) [MIR-Haiku] | Abstained [MIR-Haiku] | Context answerable [MIR-Haiku] | Judge correct (≥4) [REPO-Selene] |
|---|---|---|---|---|
| Flat RAG | 63.5% | 7.6% | 82.1% | 64.4% (716) |
| Episodic | 50.0% | 10.0% | 64.6% | 51.8% (575) |
| MEM1 | 41.4% | 31.2% | 57.2% | Not in repository report |

- **[REPO-Selene]** RAG − Episodic: +12.7 pp, bootstrap CI [+9.5, +15.8]. Context answerable: RAG 88.1%, Episodic 75.0%. Abstentions are counted as incorrect [REPO: `docs/LOCOMO_JUDGE_V3_REPORT.md`].
- **Win/loss** [REPO-Selene]: both correct 481, RAG only 235, Episodic only 94, neither 301.
- **Strict success** [REPO-Selene]: RAG 36.4%, Episodic 28.8%.
- **MEM1 has a 31.2% abstention rate** under Haiku. Its low score is partly a compliance and empty-state failure. CLAUDE.md requires these failures to be reported as pilot limitations, not papered over [REPO: `CLAUDE.md`, Working rule 8].

### 6.3 MemoryAgentBench FactConsolidation (n = 400)

| Strategy | Judge correct (≥4) [MIR-Haiku] | Context answerable [MIR-Haiku] | Judge correct (≥4) [REPO-Selene] |
|---|---|---|---|
| Flat RAG | 16.5% | 67.9% | 16.0% (64) |
| Episodic | 16.8% | 64.5% | 16.5% (66) |
| MEM1 | 11.0% | 0.0% | Not in repository report |

- **[REPO-Selene]** RAG − Episodic: −0.5 pp. Bootstrap CI [−0.15, 0.11] on paired score difference; Wilcoxon p = 0.77; exact McNemar p = 0.86. Abstain rate 7.25% (RAG) and 7.50% (Episodic) [REPO: `docs/MAB_JUDGED_ANALYSIS.md`].
- **Strict exact match** [REPO-Selene]: RAG 11.0%, Episodic 12.0%.
- **MEM1 context answerable 0.0%** [MIR-Haiku] is suspicious and is **[INFORMATION REQUIRED]** for verification. Check whether the MEM1 output format is failing for this benchmark.
- **Statistics caveat.** MAB intervals are question-level. [MTR §6.2] calls these optimistic, because there are only two independent fact lists.
- **Reading.** Both RAG and Episodic are near the floor on this benchmark under Selene, so the two-strategy comparison has little power.

### 6.4 AMA-Bench (n = 648 common to all three)

| Strategy | Accuracy [MIR-Haiku] | Mean score [MIR-Haiku] |
|---|---|---|
| Flat RAG | 8.0% | 1.19 |
| Episodic | 7.1% | 1.03 |
| MEM1 | 4.8% | 0.94 |

- Source: [MIR §9]. [MTR §6.2] reports 54 complete sessions for all three strategies, which matches 648 episodes.
- **Partial completion.** RAG and Episodic completed 59 of 66 episodes; seven failed with GPU out-of-memory. These OOM runs are Kaggle runs and are not in the repository [MIR §7; **[REPORTED]**].
- **Metric caveat.** The saved AMA smoke result uses a deterministic proxy, not an official separate-judge result [REPO: `CLAUDE.md`]. The Haiku numbers above are **[REPORTED]**.

### 6.5 Statistics

- Intervals: Wilson for proportions; cluster bootstrap over sessions or windows with 2,000 resamples; exact sign test [MTR §6.2].
- Per-question intervals are optimistic where questions are correlated within a window or session [REPO: `docs/PHASE1_METHODOLOGY_IMPLEMENTATION.md`].
- Repository analysis code computes these: `scripts/analyze_locomo.py`, `scripts/analyze_adamem.py`, `scripts/analyze_mab.py`, `scripts/analyze_ama.py` [REPO].

### 6.6 Judge Validation

- Selene against labels: QWK 0.83 (RAG) and 0.85 (Episodic) [MTR §6.2].
- Haiku second-route agreement: 9/10 on answer class and 9/10 on context score, on a LoCoMo sample [MIR §8]. Sample size is small.
- No human-labelled audit of the full judge outputs is in the repository.

### 6.7 Summary of What the Results Support

- On the AdaMem set and LoCoMo, both Selene and Haiku order RAG above Episodic, with a gap of about 13 pp on AdaMem and 13 pp on LoCoMo.
- On MemoryAgentBench, RAG and Episodic are tied under Selene.
- MEM1 is the most variable strategy. It is highest on AdaMem and lowest on LoCoMo, MAB, and AMA under Haiku. Its LoCoMo abstention rate of 31.2% is a compliance problem, not a retrieval one.
- None of these results is a leaderboard claim. Every result is pilot-scale, on a subset, with a single seed and one judge per set.

---

## 7. Remaining Tasks and Known Limitations

### 7.1 Open Engineering Tasks

| # | Task | Priority | Source |
|---|---|---|---|
| 1 | Resolve the MEM1 training conflict (SFT Qwen2.5-7B base vs Instruct QLoRA) and record the adapter path or HF ID | High | §5.3 |
| 2 | Fill the `mem1_tuned` placeholder in `configs/mem1_models.yaml` only after the tuned-model gate has run | High | [REPO] |
| 3 | Reconcile the MEM1 state budget (512 words in code vs ~1,000 tokens in [MIR]); fix the words-vs-tokens truncation at `agents/mem1/agent.py:60` or document it | High | §4.2 |
| 4 | Reconcile MEM1 generation limits (320 in config vs 2,048/2,560 in [MIR]) | High | §4.2 |
| 5 | Confirm the RAG/Episodic precision (4-bit vs fp16) for each reported result set | High | §4.2 |
| 6 | Record the Episodic importance mode for each judged result set | High | §4.2 |
| 7 | Confirm the ingest framing (`read_observation`) is in the code path used for judged runs, or add it to the repository | Medium | §4.2 |
| 8 | Investigate the MEM1 0.0% context-answerable value on MAB | Medium | §6.3 |
| 9 | Commit the Haiku judge pipeline, or state that it is external to the repository | Medium | §4.4 |
| 10 | Re-run the test suite and update the pass count (298 collected here vs 65 cited in [MIR]) | Low | §5.6 |
| 11 | Judge bias check: compare Selene and Haiku on the same items with a confusion matrix | Low | §6.1 |

### 7.2 Known Limitations

- **Pilot scale.** Single seed, subsets, one judge per result set.
- **Same-backbone judge under Selene** may favour the agent's own style [REPO: `CLAUDE.md`].
- **MEM1 runaway states** and compliance failures. Abstention is high on LoCoMo (31.2%) [MIR; MTR].
- **Read and Write-Back label limitations** (§5.4).
- **Stores never coexist,** so `WRONG_STORE` cannot be measured.
- **AMA** runs are partially complete for RAG and Episodic, and the metric is a proxy in the saved smoke result.
- **MAB** has only two independent fact lists; intervals are optimistic.
- **Hardware.** 7B configs are GPU-oriented. The repository does not reproduce the Kaggle GPU runs.
- **Hidden-size claim.** [MTR] gives 3,584 for the 7B model as "expected." It has not been confirmed in the repository, which has only 0.5B observations (896) [MTR; REPO].

### 7.3 Placeholders Still Open

- GPU platform and hours; cloud cost.
- Dataset licence checks; `locomo10.json` SHA-256.
- Schedule dates; submission date.
- Haiku version (per [MTR] §6.2); Episodic version per result set.
- Hidden-size confirmation for the 7B model.
- Test-suite screenshot; Gantt chart; training-loss figure.
- Whether the label datasets were regenerated.
- Whether the judged MEM1 run used the SFT adapter or the base model.
- Degree name: [MTR] template text says "Electronics and Communication Engineering" and the cover says "Computer Engineering". **[INFORMATION REQUIRED].**

---

## 8. Appendices

### Appendix A. Configuration Reference

| Parameter | Judged-run config `configs/phase1_adamem_mem1_7b.yaml` [REPO] | [MIR] | [MTR] App. A |
|---|---|---|---|
| Model | `Qwen/Qwen2.5-7B`, fp16, `quantization: none`, `checkpoint: base` | Qwen2.5-7B base, fp16 (MEM1); RAG/Episodic 4-bit NF4 | RAG/Episodic 4-bit |
| Temperature | Not inspected here | Not stated | 0 |
| Seed | 1337 | 42 (training) | Not stated |
| Ensemble weights | 0.34 / 0.33 / 0.33 | Not stated | Not stated |
| `is_state_max_tokens` | 512 (words in code) | ~1,000 tokens | 512 tokens |
| `max_new_tokens` | 320 | Ingest 2,048; query 2,560 | 320 |
| `reflection_max_new_tokens` | 120 | 200 | 120 |
| Importance mode | Not confirmed in judged runs | Heuristic | Constant (early), heuristic (spec) |

### Appendix B. Source Conflict Register

| # | Topic | [MIR] | [MTR] | [REPO] | Resolution in this document |
|---|---|---|---|---|---|
| 1 | MEM1 training base | Qwen2.5-7B base, fp16, LoRA | Qwen2.5-7B-Instruct, QLoRA NF4 | No training script; placeholder adapter | [MIR] primary; flagged |
| 2 | MEM1 training data | ToolSandbox + When2Call + LongMemEval | ToolBench + ALFWorld, ~5,085 | None | [MIR] primary; flagged |
| 3 | Judge model | Haiku 5.5 | Haiku (version unset); Selene for RAG/Episodic QWK | Selene-1-Mini, 4-bit, default in scripts | Both reported, labelled |
| 4 | RAG/Episodic precision | 4-bit NF4 | 4-bit | fp16 in judged config | Flagged; **[INFORMATION REQUIRED]** |
| 5 | State budget | ~1,000 tokens | 512 tokens | 512 words (truncation) | Flagged; fix recommended |
| 6 | MEM1 generation limits | 2,048 / 2,560 | 320 | 320 | Flagged |
| 7 | Ingest framing | `read_observation` tool call | Not stated | Not in repo | Reported only; flagged |
| 8 | Episodic importance | Heuristic | Constant placeholder early | Code supports all modes; default heuristic | Flagged; mode per result set needed |
| 9 | Test count | 65 passed + 13 subtests | Not stated | 298 collected | Reported only; flagged |
| 10 | Degree name | — | Two different names | — | **[INFORMATION REQUIRED]** |

### Appendix C. Repository Artifact Inventory

| Artifact | Location | Status |
|---|---|---|
| Methodology doc (repo) | `docs/PHASE1_METHODOLOGY_IMPLEMENTATION.md` | Present |
| AdaMem judged report (Selene) | `docs/AdaMem Judge Report RAG vs Episodic.md` | Present; RAG vs Episodic only |
| LoCoMo judged report (Selene, v3) | `docs/LOCOMO_JUDGE_V3_REPORT.md` | Present |
| MAB judged report (Selene) | `docs/MAB_JUDGED_ANALYSIS.md` | Present |
| Experiment roots | `experiments_*/` | Mock runs only (for example `adamem__dev__mock__20261130-153923`) |
| Output roots | `outputs/` | Mock runs only |
| Derived datasets | `datasets_*/` | None checked in |
| SQLite indexes | `db/*.sqlite` | None checked in |
| Tuned MEM1 adapter | — | Not in repository |
| MEM1 training script | — | Not in repository |

**MOCK label:** every `*mock*` root is plumbing validation only. Mock answers, hash embeddings, and mock contract responses are not performance evidence [REPO: `CLAUDE.md`].

### Appendix D. Placeholder Register

See §7.3. Each item stays open until a source or artifact resolves it. None has been filled by assumption.

---

## 9. References

The full reference list in [MTR] references [1]–[25] is carried over. Its entries were not re-verified in this document. The following items come from [MIR] and [REPO] and are cited above.

- [MIR] `REPORT_methodology_implementation.md`, MEM1 training, judging, and results methodology (Sections 1–10).
- [REPO] `docs/PHASE1_METHODOLOGY_IMPLEMENTATION.md`.
- [REPO] `docs/AdaMem Judge Report RAG vs Episodic.md`.
- [REPO] `docs/LOCOMO_JUDGE_V3_REPORT.md`.
- [REPO] `docs/MAB_JUDGED_ANALYSIS.md`.
- [REPO] `CLAUDE.md`, project rules and reporting standards.
- [MTR] `AdaMem_MidTerm_Report.docx`, references [1]–[25] (see the mid-term document for full entries).
- Selene-1-Mini-Llama-3.1-8B, `AtlaAI/Selene-1-Mini-Llama-3.1-8B`, revision `427792f1` [REPO].
- Claude Haiku 5.5 (`claude-haiku-5-5`), via Claude Code CLI [MIR §8].
