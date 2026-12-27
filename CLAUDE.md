# CLAUDE.md: AdaMem Phase 1

Guidance for Claude Code working in this repository. The checked-in code and saved artifacts are the source of truth; if this file disagrees with them, trust the repository and report the discrepancy.

## Project status

AdaMem Phase 1 is a **pilot-scale comparative memory harness**. It runs RAG, Episodic+Reflection, and MEM1 under one session/seed/strategy runner, evaluates four benchmark adapters, and generates model-free datasets for later Read, Write-Back, and Importance work.

This repository does **not** implement the later adaptive selector, routing MLP, or heterogeneous/shared memory stores. Do not describe or build those features unless requested.

### Strategies

1. **Flat RAG** — one memory per ingest observation, BGE embeddings in real runs, hash embeddings in mock runs, top-k cosine/inner-product retrieval.
2. **Episodic** — the runners use **v2** (`agents/episodic_v2/`): episodic memory with importance-triggered summaries, based on Generative Agents. The LLM rates each message 1-10; when ratings since the last summary reach 75, one call summarizes those messages. Retrieval weights recency/relevance/importance 0.5/3/2 (authors' released code), each normalized per query. Ratings and summaries are reused through `outputs/episodic_cache/` (real runs only). Requires a `configs/phase5_*` config; older configs are rejected when Episodic is selected. The previous version is kept unchanged in `agents/episodic/` for reference and is not run. Results of both use the strategy name `episodic`; `_episodic_version: episodic_v2` in the run config marks v2.
3. **MEM1** — one compact internal state rewritten after ingest. Legacy mode is `legacy_prompt`; optional `contract_v1_1` mode is registry/config-driven.

All stores are independent. `reset()` must start every strategy from a clean state.

## Repository layout

```text
schema/               Canonical TaskSession and Turn types and validation
benchmarks/           LoCoMo, AdaMem, MAB, AMA, and synthetic loaders
agents/               Shared interface and rag/, episodic/ (previous), episodic_v2/ (current), mem1/
llm/                  Qwen/mock backends and model registry/routing
runner/               Session -> seed -> strategy loop, checkpoints, resume, logging
logging_/             ArtifactWriter and raw JSON/NumPy artifacts
tools/                Recorded tool-call replay only
evaluator/            Benchmark metric dispatch and LoCoMo/AdaMem/MAB/AMA scorers
comparison/           Strategy comparison and winner logic
labeling/             Model-free read, write-back, and importance datasets
db/                   SQLite artifact indexes; not the source of truth
scripts/              Benchmark runners, analysis, rescore, preflight, and summarization
configs/              Frozen dev/pilot configs and MEM1 contract/model registries
docs/                 Handoff, benchmark, setup, and verification documents
tests/                Unit and integration tests
experiments_*/        Saved raw and processed runs
 datasets_*/           Generated datasets and label data
db/*.sqlite           Generated indexes for the corresponding run roots
```

## Canonical execution model

The canonical contract is `TaskSession` containing ordered `Turn` objects.

### Turn roles

- `ingest`: call `agent.observe(turn)`; update memory; never generate or score an answer.
- `query`: call `agent.retrieve(turn)` and `agent.generate(turn, context)`; never write back; normally score.
- `turn`: legacy lifecycle `retrieve -> generate -> write`; score only when `scored` or ground truth indicates it.

For non-ingest turns, `ToolReplayer` supplies only recorded tool calls/results. Never call live benchmark tools or external APIs.

### Runner invariants

- Run order is `session -> seed -> strategy`.
- Every strategy gets a fresh `reset()` for each run.
- RAG, Episodic, and MEM1 stores remain isolated.
- Evaluation dispatch is selected from `turn.metadata["metric"]`; benchmark-specific logic belongs in the benchmark loader and evaluator, not agent implementations.
- Each strategy run writes `checkpoints/<turn_id>/complete.json` and `turn.json`; resume continues only across contiguous complete checkpoints.
- Raw artifacts under `experiments_<name>/raw/<benchmark>/<session>/<strategy>/seed<seed>/` are authoritative. SQLite and `datasets_*` are derived outputs.

### Stable IDs

Preserve the existing naming conventions:

- Turns: `D{s}_{t}`
- LoCoMo questions: `q{idx:04d}`
- RAG memories: `rag_<turn_id>`
- Episodic memories/reflections: `epi_<turn_id>` / `refl_<turn_id>`
- MEM1 state: `is_state`

Do not introduce non-deterministic IDs into saved run data.

## Benchmarks and metrics

### LoCoMo

- Loader: `benchmarks/locomo.py`
- Runner: `scripts/run_locomo.py`
- Metric: `evaluator/locomo_metrics.py`, dispatched as `locomo_f1`
- Rescoring: `scripts/rescore_locomo.py`
- Analysis: `scripts/analyze_locomo.py`, `scripts/summarize_locomo.py`
- Configs: `configs/phase5_locomo_dev.yaml`, `configs/phase5_locomo_episodic_v2_7b.yaml`

Category 5 is excluded in Phase 1 config. LoCoMo is scored primarily with strict/lenient token-F1 diagnostics.

### Custom AdaMem

- Loader: `benchmarks/adamem.py`
- Runner/analyzer: `scripts/run_adamem.py`, `scripts/analyze_adamem.py`
- Metric: `evaluator/adamem_metrics.py`, dispatched as `adamem_hybrid`
- Configs: `configs/phase5_adamem_dev.yaml` (pilot), `configs/phase5_adamem_episodic_v2_7b.yaml` (main)
- Data guidance: `benchmarks/adamem/README.md`

The main source set is 646 independent task episodes from 50 sessions. Pilot configs select the separate five-session pilot subset. The configured judge is the same Qwen backbone as the agent and may be biased.

### MemoryAgentBench

- Loader: `benchmarks/memoryagentbench.py`
- Runner/analyzer: `scripts/run_mab.py`, `scripts/analyze_mab.py`
- Metric: `evaluator/mab_metrics.py`, dispatched as `mab_match`
- Configs: `configs/phase5_mab_dev.yaml`, `configs/phase5_mab_episodic_v2_7b.yaml`

The implemented dev subset is FactConsolidation/Conflict_Resolution. The upstream ingestion chunk size is 4096 tokens. Upstream nominal context length and locally measured context length are not guaranteed to be identical.

### AMA-Bench

- Loader: `benchmarks/ama_bench.py`
- Runner/analyzer: `scripts/run_ama.py`, `scripts/analyze_ama.py`
- Metric: `evaluator/ama_metrics.py`, dispatched as `ama_match`
- Optional judge: `evaluator/ama_judge.py`, `scripts/judge_ama.py`
- Configs: `configs/phase5_ama_dev.yaml`, `configs/phase5_ama_episodic_v2_7b.yaml`

AMA tool traces are replayed. The saved smoke result uses a deterministic proxy, not an official separate-judge result.

## MEM1 contract and model registry

`legacy_prompt` remains the default and must preserve legacy prompts, parsing, artifacts, and behavior byte-identically.

`contract_v1_1` is opt-in through:

- `configs/mem1_contract.yaml`
- `configs/mem1_models.yaml` or `configs/mem1_models_15b_pilot.yaml`
- benchmark configs with `mem1.interface: contract_v1_1`
- prompt files in `agents/mem1/prompts/`

Do not hard-code contract tag names or rules into Python. Contract profiles and schema belong in the YAML and prompt files.

Contract rules:

- Ordered input sections are `<user>`, `<tools>`, `<context>`, `<IS>`, `<tool_result>` as applicable.
- An ingest/query continuation must contain exactly one `<IS>` and exactly one of `<tool_call>` or `<output>`.
- Stray tool calls are recorded and ignored, never executed.
- Query-time generated state is discarded; answer extraction uses `<output>` in contract mode.
- Base and tuned models share the builder, parser, and validator; only the prompt/profile and model route differ.

The current tuned checkpoint is a placeholder in `configs/mem1_models.yaml`. Do not claim a tuned-model gate has run.

## Environment and commands

Current CPU/pilot assumptions:

- Python 3.11 or 3.12.
- Real small-model runs use CPU, float32, and `Qwen2.5-0.5B-Instruct` or `Qwen2.5-1.5B-Instruct` in dev/pilot configs.
- 7B configs are staged or GPU-oriented and are not proven through tuned weights.
- 32K MAB contexts and real 7B runs can be long or exceed local RAM; inspect saved artifacts first.

Create the environment from `docs/ADAMEM_PHASE1_TEAM_DEMO_SETUP.txt` as needed. Core mock/demo dependencies are NumPy, PyYAML, pytest, SentenceTransformers/Transformers, pyarrow, tiktoken, NLTK, and optionally FAISS; NumPy is the fallback for retrieval.

### Tests

Use the smallest relevant test for an edit, and run the broader existing suite after shared runner/agent/evaluator changes:

```bash
python -m pytest -q -p no:cacheprovider
```

Also preserve these direct smoke commands when their relevant module changes:

```bash
python tests/test_locomo.py
python tests/test_runner_roles.py
python tests/test_scoring_v2.py
python tests/test_mem1_contract.py
```

Additional tests cover AdaMem, MAB, AMA, prompt hooks, and model registry.

### Mock smoke runs

```bash
python scripts/run_locomo.py --mock --num-windows 1
python scripts/run_adamem.py --mock --subset pilot
python scripts/run_mab.py --mock --num-contexts 1
python scripts/run_ama.py --mock --num-episodes 1
```

Mock runs validate plumbing only. Mock answers, hash embeddings, and mock contract responses are not performance evidence.

### Real runs

```bash
python scripts/run_locomo.py --config configs/phase5_locomo_dev.yaml
python scripts/run_adamem.py --config configs/phase5_adamem_dev.yaml
python scripts/run_mab.py --config configs/phase5_mab_dev.yaml
python scripts/run_ama.py --config configs/phase5_ama_dev.yaml
```

Before a real run, inspect existing result roots and obtain explicit approval because model work may download weights and consume substantial time/RAM.

### Offline post-processing

```bash
python scripts/rescore_locomo.py <experiments_root> [--datasets D]
python scripts/analyze_locomo.py <experiments_root>
python scripts/analyze_adamem.py <experiments_root>
python scripts/analyze_mab.py <experiments_root>
python scripts/analyze_ama.py <experiments_root>
```

Rescoring requires no model calls and keeps `*_v1.json` backups.

## Label generation

`labeling/` writes model-free derived datasets:

- Read MLP labels
- Write-Back MLP labels
- Importance labels from saved runs and hidden states

Do not add model calls to labeling. Preserve the existing train/validation/test and evidence limitations. `WRONG_STORE` is unavailable while strategy stores are isolated.

Known label issues:

- Several Read features are placeholders.
- Many Read labels arise from F1 ties.
- No session-level split is implemented for the custom benchmark.
- Write labels lack true wrong-store counterfactual evidence.
- Importance data still inherits Episodic/RAG implementation limits.

Do not enable tie-margin or strength-significance gating unless explicitly requested.

## Installed CLI Skills

Use the installed skills when operating these platforms:

- **`kaggle-cli`** — Kaggle CLI commands and workflows for kernels/notebooks, datasets, models, logs, status, outputs, authentication, and accelerator quota.
- **`colab-operator`** — Google Colab CLI workflows for remote sessions, GPU/TPU allocation, script/notebook execution, file transfers, usage, and session management.

Read the relevant skill before using its platform. Prefer its guidance and the installed CLI's `--help` output over remembered or guessed commands. Do not create additional skills, plugins, or subagents unless I explicitly ask.

### Google Colab operations

- The Colab CLI is installed in `ClaudePython`.
- Google authentication is configured using **Application Default Credentials (ADC)**. Always use ADC; do not start the interactive OAuth2 flow again.
- Put `--auth=adc` before the subcommand. Examples:

```bash
colab --auth=adc whoami
colab --auth=adc sessions
colab --auth=adc usage
```

- Follow `colab-operator` for all other Colab commands. Do not print or expose ADC credential files, tokens, or authorization codes.
- Creating a Colab session allocates remote compute and may consume limited or paid resources. Get my explicit approval before creating a session, allocating a GPU/TPU, or starting training. State the accelerator and expected work first. Never assume a GPU is available.
- Do not modify or stop sessions that I did not ask you to manage.

## Working rules

1. Inspect code and saved artifacts before changing them.
2. Follow existing file and naming conventions;
3. Ask before architectural changes, benchmark agent signatures, runner contracts, label semantics.
4. Never overwrite or delete existing `experiments_*`, `datasets_*`, or `db/*.sqlite` artifacts. Use a fresh config and new output/dataset/database roots.
5. Never edit a frozen config or rerun output root once a run has begun; create a copy for a new experiment.
6. If a change affects RAG/Episodic behavior or tooling, account for MEM1 too and keep every metric/table capable of showing all three strategies.
7. Do not add retention-boosting instructions to MEM1 prompts.
8. Do not paper over low compliance or empty-state failures. Report them as pilot limitations.
9. Mock results must be labeled as mock/plumbing. Real claims require model size, device, seed, sample size, subset, metric, and abstention rate.
10. Rescoring and label generation must remain reproducible from raw saved artifacts without model calls.


## Before reporting results

Compare only identical frozen sessions/windows/episodes and seeds. Use the benchmark's own evaluator; state mock versus real; disclose model size/device and abstention; distinguish strict F1/token matching, judge score, proxy score, retrieval recall, and task success. Do not call pilot results leaderboard evidence.