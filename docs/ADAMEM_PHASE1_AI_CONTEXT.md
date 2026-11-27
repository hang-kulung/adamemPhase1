# AdaMem Phase 1 — AI Context and Implementation Handoff

> Purpose: This document gives a future AI coding agent or project assistant enough repository context to work on AdaMem Phase 1 without relying on earlier chat history. It distinguishes implemented code, real-model pilot results, mock runs, and unresolved issues. The repository code and saved artifacts are the source of truth.

## 1. Project summary

AdaMem Phase 1 is a research harness for comparing memory strategies on benchmark sessions:

1. **Flat RAG** — stores observations as independent memories and retrieves by embedding similarity.
2. **Episodic memory** — stores episodes/reflections and retrieves with recency, relevance, and importance weights.
3. **MEM1** — maintains one compact working state and rewrites it after ingest turns.

The shared runner executes every strategy over canonical sessions, saves turn-by-turn checkpoints and raw responses, evaluates scored questions, compares strategies, and generates model-free training datasets for later Read MLP, Write-Back MLP, and Importance Scorer work.

The project is currently pilot-scale infrastructure, not a completed leaderboard or production memory system.

Important design rule:

- RAG, Episodic, and MEM1 stores are independent.
- A write to one strategy is not visible to another strategy.
- Query turns retrieve and generate but do not write back.
- Recorded tools are replayed; benchmark runners do not call live external tools.
- Mock and real-model artifacts must not be treated as comparable performance evidence.

---

## 2. Repository structure

```text
agents/                 Shared interface plus RAG, Episodic, and MEM1 implementations
benchmarks/             Benchmark loaders and session adapters
schema/                 Canonical TaskSession and Turn types
runner/                 Task-first session, seed, strategy, checkpoint, and evaluation loop
llm/                    Qwen backend, mock backend, and model registry/routing
logging_/               JSON artifacts and checkpoint publication
logging_/artifact_writer.py
  / 
comparison/             Winner/ranking logic
tools/                  Recorded tool-call replay
labeling/               Read MLP, write MLP, and importance label generators
evaluator/              Benchmark metric dispatch and scoring
configs/                Frozen configurations and model registries
scripts/                Benchmark runners and analysis scripts
datasets_* /            Generated label datasets
experiments_* /         Raw/processed experiment artifacts
db/                     SQLite indexes
docs/                   Benchmarks, pilots, handoff, and implementation reports
tests/                  Unit and integration coverage
```

Start with:

1. `docs/ADAMEM_PHASE1_PROJECT_HANDOFF.md`
2. `schema/task_session.py`
3. `agents/base.py`
4. `agents/rag/agent.py`
5. `agents/episodic/agent.py`
6. `agents/mem1/agent.py`
7. `runner/experiment_runner.py`

---

## 3. Shared data model

The canonical benchmark representation is in `schema/task_session.py`.

### TaskSession

A `TaskSession` contains:

- stable `session_id`
- benchmark name
- task and reward types
- ordered `Turn` objects
- replayable tool records
- artifacts
- ground truth/evidence metadata

### Turn

A `Turn` contains:

- stable `turn_id`
- role
- observation/question text
- expected answer
- category
- evidence turn IDs
- available tool-call IDs
- metadata
- optional scoring/write overrides

### Turn roles

`ingest`

- Calls `agent.observe(turn)`.
- Updates RAG/Episodic/MEM1 memory.
- Generates no answer by normal benchmark semantics.
- Is not scored.

`query`

- Calls `agent.retrieve(turn)`.
- Calls `agent.generate(turn, retrieved_context)`.
- Does not write back.
- Is normally scored.

`turn`

- Legacy lifecycle: retrieve → generate → write.
- Is scored if an expected answer or requirement is present.
- Still supported for older flows but not the preferred ingest/query benchmark mapping.

### Session validation

`TaskSession.validate()` checks:

- turns are nonempty
- turn IDs are unique and filesystem-safe
- tool calls reference known replay records
- query ground-truth evidence IDs refer only to earlier ingest/turn records
- a query has an expected answer unless marked no-answer

---

## 4. Shared agent interface

`agents/base.py` defines:

- `retrieve(turn)`
- `generate(turn, retrieved_context)`
- `write(turn, generation)`
- `observe(turn)`
- `reset()`
- `get_state_snapshot()`

Artifact records are dataclasses:

- `RetrievalRecord`
- `WriteRecord`
- `GenerationRecord`

The runner saves:

- conversation prompt/response
- retrieval records
- write records
- state snapshots
- generation/retrieval/write timing
- hidden-state vectors
- evaluation entries
- complete checkpoints

A per-turn `complete.json` marker is committed after a `turn.json` checkpoint. Resume logic expects a contiguous run of complete turns.

---

## 5. RAG agent

Implementation: `agents/rag/agent.py`.

### Storage

- Every ingest observation becomes a separate memory.
- Legacy `turn` writes store both observation and generated response.
- Memory IDs are deterministic: `rag_<turn_id>`.
- Source turn IDs are retained for evidence analysis.

### Embedding

Real mode:

- `BAAI/bge-small-en-v1.5`
- 384-dimensional vectors
- normalized embeddings
- cosine inner-product retrieval

Mock mode:

- deterministic SHA-256-derived hash vectors
- no semantic retrieval
- used only for pipeline/plumbing tests

### Retrieval

- top-k cosine search
- FAISS `IndexFlatIP` when installed
- NumPy matrix fallback otherwise
- default top-k is 5

### Limitations

- There is no consolidation or deletion.
- Every observation remains independently retrievable.
- BGE's encoder can truncate input at its embedding sequence limit even though the stored text remains complete.
- Flat RAG has no explicit reranking, temporal decay, or learned write policy.

---

## 6. Episodic agent

Implementation: `agents/episodic/agent.py`.

### Storage

- Episodes are stored in an in-memory SQLite table.
- Ingest turns become ordinary episodes.
- Every configured interval—normally five turns—a reflection is generated by the LLM.
- Reflections become retrievable episodes and retain source episode IDs/turn IDs.

### Importance

Phase 1 uses placeholders:

- ordinary episode importance: `5.0`
- reflection importance: `6.0`

There is no trained Importance Scorer in this phase.

### Retrieval

The score combines:

- normalized recency
- normalized query relevance
- normalized importance

Default weights:

```text
recency:   0.34
relevance: 0.33
importance: 0.33
```

Normalization is performed across candidate episodes for every query.

### Limitations

- Per-query min-max normalization can suppress or distort meaningful score differences.
- The constant importance values do not measure actual importance.
- Reflection prompts join source text and are not explicitly context-truncated.
- Episodic benchmark comparisons are currently confounded and should not be treated as a final episodic-memory result.

---

## 7. MEM1 agent

Implementation: `agents/mem1/agent.py`.

MEM1 maintains one string `_is_state`.

### Legacy prompt mode

Legacy mode remains the default if no model registry is provided.

Ingest:

- Sends the current state and new observation to the model.
- Extracts the first nonempty `<IS>...</IS>` block.
- Keeps the prior state if no valid state is found.
- Legacy state is capped at `is_state_max_tokens` using whitespace words.

Query:

- The post-ingest state is the only retrieved memory item.
- The answer prompt requests `<answer>...</answer>`.
- Query generation does not update state.

Legacy artifacts and prompts should remain byte-identifiable and backward-compatible.

### Contract v1.1 mode

This implementation is under:

- `agents/mem1/contract.py`
- `agents/mem1/prompts/`
- `configs/mem1_contract.yaml`
- `configs/mem1_models.yaml`

The contract defines:

- input tag names and order
- output tags
- JSON tool-call schema
- MCP-style tool-result schema
- benchmark observation slots
- strict and lenient validation
- prompt profiles
- ingest/query policies

Contract input order is:

```xml
<user>...</user>
<tools>{"tools":[]}</tools>
<context>...</context>
<IS>previous state</IS>
<tool_result>JSON</tool_result>
```

A contract continuation is supposed to contain:

```xml
<IS>new state</IS>
<tool_call>{"name":"...","arguments":{...}}</tool_call>
```

or:

```xml
<IS>new state</IS>
<output>answer</output>
```

The model must not generate both alternatives or generate `<context>`/`<tool_result>`.

### Contract behavior

- Exactly one nonempty `<IS>` may update state.
- Missing, duplicate, empty, malformed, or wrong-order state blocks retain the previous state.
- Stray ingest tool calls are logged and never executed.
- Query tool calls are format failures; the current query policy does not execute tools or retry.
- Query `<IS>` is logged/discarded and does not alter memory.
- Strict and lenient flags are stored with raw continuations.

### Model/profile design

The selected design intends:

- RAG: base Qwen2.5-7B
- Episodic: base Qwen2.5-7B
- MEM1: fine-tuned MEM1 adapter
- hidden states: base model with adapter disabled
- judge: base model

For local format pilots, MEM1 can instead route to a base or instruct model such as Qwen2.5-1.5B-Instruct with `base_instructed`.

The fine-tuned adapter location remains a placeholder. No tuned-weight 7B compliance gate has passed.

---

## 8. Benchmark implementations

## 8.1 LoCoMo

Loader: `benchmarks/locomo.py`

Entrypoint: `scripts/run_locomo.py`

Evaluation: `evaluator/locomo_metrics.py`

Analysis: `scripts/analyze_locomo.py`, `scripts/summarize_locomo.py`, `scripts/rescore_locomo.py`

### Data and session construction

- Source: `benchmarks/locomo/data/locomo10.json`
- Conversations are grouped into session windows.
- Dialogue turns become ingest observations.
- Gold questions become scored query turns.
- A configured window normally contains one LoCoMo session sequence.
- Phase 1 includes LoCoMo categories 1–4 and excludes category 5.

### Scoring

The shared LoCoMo extractor supports:

1. `<output>...</output>`
2. `<answer>...</answer>`
3. fallback text after stripping `<IS>`

Strict LoCoMo scoring includes:

- normalized token F1
- Porter stemming
- strict success threshold of 0.5
- abstention detection
- date-gold/date-exact checks
- category-specific success and diagnostics

### Saved real pilots

**LoCoMo 0.5B CPU**

- File root: `experiments_locomo_dev/`
- 3 windows from `conv-26`
- 21 questions per strategy
- RAG: 0/21 strict success
- Episodic: 1/21 strict success
- MEM1: 0/21 strict success
- Results were affected heavily by 0.5B compliance and answer quality.

**LoCoMo 1.5B CPU**

Two separate runs exist:

- `experiments_locomo_15b/`
- `experiments_locomo_mem1_15b_pilot/`

The 20-window 1.5B RAG/Episodic run covered 124 questions:

- RAG strict task success: 0.387
- RAG strict mean F1: 0.401
- RAG evidence availability: 0.815
- Episodic strict task success: 0.194
- Episodic strict mean F1: 0.196
- Episodic evidence availability: 0.435

The same run paired RAG better on 32 questions, Episodic better on 8, both on 16, and neither on 68.

These 20 windows have no multi-hop questions because they were built as single LoCoMo windows.

**LoCoMo 1.5B contract pilot**

- File root: `experiments_locomo_mem1_15b_pilot/`
- 1 window: `locomo_conv-26_s18`
- 24 ingest turns and 13 questions
- Model: untuned `Qwen2.5-1.5B-Instruct`
- Profile: `base_instructed`
- Interface: contract v1.1
- MEM1 strict format: 1/24 ingest turns compliant
- Query strict format: 0/13 compliant
- MEM1 strict task success: 0/13
- MEM1 mean F1: approximately 0.008
- No length-exceeded or truncated continuations
- All 13 query responses were format failures.

The pilot confirms that contract logging and routing work. It does not confirm that the untuned 1.5B model can follow the contract.

---

## 8.2 Custom AdaMem benchmark

Loader: `benchmarks/adamem.py`

Entrypoint: `scripts/run_adamem.py`

Evaluation: `evaluator/adamem_metrics.py`

Analysis: `scripts/analyze_adamem.py`

### Data

- Main source: 50 sessions and 646 tasks.
- Pilot source: five sessions and 25 tasks.
- Each task becomes an independent episode/session.
- The conversation is ingested before the associated question.
- Tool outputs and artifacts are replayed as static text.
- No live benchmark tools are invoked.

### Scoring

AdaMem uses:

- a same-backbone Qwen judge for primary task success
- deterministic normalized answer matching as a diagnostic
- RAG/Episodic graph evidence mapping
- MEM1 state token recall/content overlap as a proxy

MEM1 graph coverage is not real retrieval recall because MEM1 has no external source-ID store.

### Saved real pilot

- File root: `experiments_adamem_dev/`
- 5 sessions × 5 tasks × 3 strategies
- Model: 0.5B-Instruct CPU
- Same-backbone judge results:
  - Episodic: 22/25, 88%
  - RAG: 19/25, 76%
  - MEM1: 13/25, 52%
- Deterministic normalized accuracy: 0% for all strategies
- Episodic/RAG had one or more judge parsing problems

Interpretation limits:

- the judge is the same kind of model as the answer generator
- the pilot contains only 25 tasks
- the 646-task main set has not been fully run
- deterministic and judge success are not directly equivalent

---

## 8.3 MemoryAgentBench

Loader: `benchmarks/memoryagentbench.py`

Entrypoint: `scripts/run_mab.py`

Evaluation: `evaluator/mab_metrics.py`

Analysis: `scripts/analyze_mab.py`, `scripts/summarize_mab.py`

### Data

- Local FactConsolidation dataset under `benchmarks/memoryagentbench/data/`
- Phase 1 pilot uses `Conflict_Resolution`.
- Upstream chunks are ingested in 4096-token chunks.
- Development config covers selected 6000 and 32000 nominal context lengths.
- Scenarios include single-hop and multi-hop fact consolidation.

### Scoring

Primary success uses normalized substring matching with aliases.

Strict exact matching is diagnostic only.

The source split lacks structured gold evidence positions, stale-answer annotations, and reliable evidence recall data.

### Saved real dev run

- File root: `experiments_mab_dev/`
- 4 contexts × 3 strategies × 10 questions
- 40 questions per strategy
- Model: 0.5B-Instruct CPU
- RAG: 11/40 success
- Episodic: 10/40 success
- MEM1: 3/40 success
- MEM1 abstention: 19/40
- RAG abstention: 0/40
- Episodic abstention: 1/40

32K runs were expensive and substantially slower than 6K runs. These timings should not be extrapolated as scaling benchmarks.

### Limits

- only one context per nominal size/subset cell
- only ten questions per context
- no gold evidence positions
- nominal upstream lengths do not perfectly match locally measured Qwen tokens
- no clean evidence-conditioned reader score

---

## 8.4 AMA-Bench

Loader: `benchmarks/ama_bench.py`

Entrypoint: `scripts/run_ama.py`

Evaluation: `evaluator/ama_metrics.py`

Optional judge: `evaluator/ama_judge.py`, `scripts/judge_ama.py`

Analysis: `scripts/analyze_ama.py`

### Data

- Source: recorded tool trajectories and open-ended QA records
- Question types: A, B, C, D
- Initial Phase 1 domains: TEXT2SQL and WEB
- Episodes are serialized and capped below a configured token threshold.
- Tool calls/results are replayed from fixtures.
- No real API or database call is made.

### Scoring

The saved real smoke used `ama_proxy_v1`, a deterministic lexical/numeric proxy.

An optional judge exists, but it was disabled in the real CPU smoke and mock development runs.

### Saved real smoke

- File root: `experiments_ama_cpu_smoke/`
- Episode: `ama_text2sql_128`
- 11 ingest turns and 12 questions
- Model: 0.5B-Instruct CPU float32
- Proxy success: 0/12 for RAG, Episodic, and MEM1
- Mean proxy F1:
  - RAG: 0.173
  - Episodic: 0.163
  - MEM1: 0.020
- MEM1 abstained on 12/12
- MEM1 format success: 0
- MEM1 persisted states: all 11 empty

The episode contained many HTTP 500 tool outcomes, making it error-heavy and unsuitable for a clean benchmark-quality conclusion.

### Limits

- proxy score is not the official AMA judge metric
- no official AMA judge run in the smoke
- no gold evidence turn IDs
- one short episode only
- tool traces are fixed replays

---

## 9. Mock runs

Mock runs use:

- `MockBackend`
- deterministic hash embeddings
- `--mock` or `_mock` output suffixes
- no real model downloads or GPU inference

Representative mock roots include:

- `experiments_dev_mock/`
- `experiments_locomo_dev_mock/`
- `experiments_adamem_dev_mock/`
- `experiments_mab_dev_mock/`
- `experiments_ama_dev_mock/`
- `experiments_*_mem1_7b_mock/`

Mock runs validate:

- loaders
- session construction
- agent routing
- turn ordering
- logging
- evaluator plumbing
- artifact shape
- comparison and dataset generation

Mock results are not model-quality evidence.

The MEM1 7B mock pre-flight passed harness checks for LoCoMo, AdaMem, MAB, and AMA. It did not test a real fine-tuned model.

---

## 10. Model registry and contract files

### Files

- `configs/mem1_contract.yaml` — contract tags, schemas, policies, and strict/lenient rules
- `configs/mem1_models.yaml` — intended 7B model and tuned-adapter registry
- `agents/mem1/prompts/instruction_base.md` — base-format profile
- `agents/mem1/prompts/instruction_tuned.md` — tuned-profile text placeholder/supplied text
- `agents/mem1/prompts/ingest_user.txt` — neutral ingest request
- `configs/phase1_*_mem1_7b.yaml` — isolated 7B benchmark configurations
- `configs/phase1_locomo_mem1_15b_pilot.yaml` — base 1.5B format pilot
- `configs/mem1_models_15b_pilot.yaml` — 1.5B pilot routing registry

### Legacy compatibility

Without `models_file`, or with `mem1.interface: legacy_prompt`, runners preserve legacy prompt behavior.

Contract and registry metadata are hashed and recorded in run config artifacts:

- models file content/SHA-256
- contract file SHA-256
- prompt profile SHA-256s
- ingest text SHA-256
- model key routing
- interface mode
- prompt profile

The checkpoint/config hash is intended to prevent a resumed run from mixing configurations.

---

## 11. Artifact layout

Each strategy run normally contains:

```text
raw/<benchmark>/<session>/<strategy>/seed<seed>/
  config.json
  status.json
  conversation.json
  retrieval.json
  writes.json
  memory_state.json
  memory_dump/
  checkpoints/<turn_id>/turn.json
  checkpoints/<turn_id>/complete.json
  hidden_states/
  evaluation.json
  metrics.json
  timings.json
  tool_replay.json
```

Important interpretation rules:

- `status.json` indicates runner completion, not answer quality.
- `conversation.json` contains prompts and raw model continuations.
- `writes.json` contains state updates and format diagnostics.
- `retrieval.json` contains evidence/retrieval state.
- `evaluation.json` contains scored turn-level results.
- `metrics.json` contains aggregate results.
- SQLite is an index, not the source of truth.

---

## 12. Label dataset generation

### Read MLP

Reads saved run comparison/evaluation/retrieval artifacts.

It can label which strategy produced the best success and mean accuracy for a task/session.

### Write MLP

Examines later answer correctness and whether a specific memory was retrieved or used.

### Importance Scorer

Builds provenance/evidence tiers from source turns and gold evidence.

### Known label gaps

- `WRONG_STORE` is unavailable while stores are isolated.
- `retrieval_confidence` and highest retrieval weight require a trained Read MLP.
- MAB lacks gold evidence-position labels.
- AMA lacks gold evidence turn IDs.
- Session-level train/validation/test splitting is not complete.
- A leaderboard-style tie can leave a read dataset empty.
- Placeholder importance features are not trained quality features.

---

## 13. Current completed work

### Infrastructure

- canonical `TaskSession`/`Turn` representation
- RAG implementation
- Episodic implementation
- legacy MEM1 implementation
- contract v1.1 MEM1 implementation
- model registry and per-role model routing
- mock Transformers backend
- hidden-state extraction support
- tool replay
- task-first runner
- checkpoint/resume support
- raw conversation/retrieval/write artifacts
- SQLite index
- strategy comparison
- label dataset generation

### Benchmarks

- LoCoMo loader/evaluator/analysis/rescore scripts
- Custom AdaMem loader/evaluator/analysis
- MAB loader/evaluator/analysis/summarization
- AMA loader/evaluator/proxy/optional judge/analysis

### Pilots

- LoCoMo 0.5B CPU pilot
- LoCoMo 1.5B pilot and 20-window run
- LoCoMo 1.5B MEM1 contract-format pilot
- AdaMem 0.5B 25-task pilot
- MAB 0.5B 4-context/40-question-per-strategy run
- AMA 0.5B one-episode CPU smoke
- Mock 7B pre-flight and benchmark integration plumbing

### Documentation

- Project handoff
- MAB inspection/resume/analysis reports
- AMA phase reports
- MEM1 contract setup/report
- 1.5B LoCoMo pilot config and registry

---

## 14. Current limitations and unresolved problems

### 14.1 MEM1 compliance

- Untuned 1.5B emits JSON/tool-like responses instead of contract sections.
- Untuned MEM1 states become conversational, generic, or malformed.
- The 1.5B format pilot had 2.7% strict format compliance across ingest/query records.
- The 7B and fine-tuned adapter compliance gates remain incomplete.
- Tuned adapter/merged weights are unavailable.

### 14.2 1.5B contract pilot finding

The pilot proves infrastructure but fails format quality:

- 24 ingest turns
- 13 query turns
- ingest strict format: 1/24
- query strict format: 0/13
- MEM1 task success: 0/13
- no prompt length exceeded
- retrieved state lost important road-trip facts

This is a format-baseline failure, not evidence that the contract design or tuned MEM1 weights are unusable.

### 14.3 Episodic memory

- importance is constant, not learned
- min-max normalization is query-local and potentially confounded
- reflection quality and context limits are not audited
- Episodic can behave more like recency/recent evidence than a learned episodic store

### 14.4 AdaMem judge

- uses the same backbone as the answer strategy
- can create self-evaluation bias
- judge parse failures occurred in pilot runs
- deterministic accuracy disagreed sharply with judge scores
- 646-task main set remains unrun

### 14.5 MAB

- only four contexts in the real dev run
- no structured evidence positions
- cannot establish evidence recall correctly
- 32K timing is expensive and one-sample
- strict exact-match and normalized match differ in interpretation

### 14.6 AMA

- real smoke uses a proxy rather than the official judge
- only one error-heavy TEXT2SQL episode
- no evidence turn IDs
- no real tool calls
- the separate judge remains unrun

### 14.7 LoCoMo

- 0.5B and 1.5B runs are CPU and small-scale
- 20-window 1.5B run is no multi-hop evidence
- 3-window 0.5B pilot has correlated questions
- strict question success should not be generalized to 7B

### 14.8 Context and prompt accounting

- some 1.5B pilot artifacts report prompt tokens incorrectly
- episodic reflection prompts do not have explicit truncation policy
- source episode token limits do not reserve generation or chat-template overhead
- prompt length, output length, and max position embeddings need a shared preflight check

### 14.9 Dataset quality

- no session-level leakage-safe split for 646 AdaMem tasks
- no true `WRONG_STORE` counterfactual label
- Read-MLP confidence features are placeholders
- evidence labels are incomplete for MAB/AMA
- ties can produce empty read-training partitions

### 14.10 Execution feasibility

- no production 7B GPU run
- no tuned adapter or merged checkpoint
- no full benchmark-wide multi-seed evaluation
- 32K MAB runs can take hours
- memory and time budgets differ by device
- cached Hugging Face resources remain necessary

---

## 15. Safe continuation protocol for future AI agents

Before changing code:

1. Read this document and the relevant benchmark handoff.
2. Inspect saved artifacts before rerunning models.
3. Distinguish mock, real pilot, dev, smoke, and 7B contract runs.
4. Do not overwrite existing `experiments_*`, `datasets_*`, or database artifacts.
5. Create a separate config and output root for new runs.
6. Do not install dependencies or perform a real model run without approval.
7. Preserve legacy prompt mode as the default.
8. Record model, base checkpoint, adapter, profile, contract, chat template, seed, subset, and config hashes.
9. Run mock/unit tests before real-model tests.
10. Do not interpret a format pilot as benchmark quality.

Before claiming benchmark superiority:

- compare identical frozen sessions/windows/episodes
- freeze seeds and question lists
- use the same model/device if possible
- preserve the benchmark-specific evaluator
- report sample size and abstention rate
- disclose judge bias or proxy scoring
- label all mock and infrastructure runs explicitly

---

## 16. Recommended next implementation priorities

1. Obtain and configure the exact tuned MEM1 checkpoint/base model.
2. Run a real 1.5B or 7B contract pre-flight with the freeze sample.
3. Fix prompt-token and context-length accounting.
4. Audit Episodic normalization and retrieval scoring.
5. Add evidence and stale-answer annotations for MAB/AMA where possible.
6. Add session-level leakage-safe train/validation/test splits.
7. Complete a frozen-window LoCoMo run across RAG/Episodic/MEM1.
8. Run AdaMem pilot before scaling to 646 tasks.
9. Run AMA on error-free representative episodes rather than the smoke episode.
10. Add a separate non-self judge for AdaMem and official AMA evaluation if available.

---

## 17. Short project orientation for prompts

Use this summary when starting a new AI chat:

> AdaMem Phase 1 compares RAG, Episodic memory, and MEM1 over LoCoMo, a custom AdaMem graph benchmark, MemoryAgentBench, and AMA-Bench. All benchmark loaders emit canonical `TaskSession`/`Turn` objects. The runner uses ingest/query roles, deterministic tool replay, raw per-turn artifacts, hidden-state extraction, and independent agent stores. RAG embeds observations, Episodic stores episodes/reflections with weighted retrieval, and MEM1 maintains one compact state. Legacy MEM1 remains available. A v1.1 contract mode, prompt profiles, and model registry are implemented, but tuned adapter weights are unavailable. Saved real pilots use 0.5B/1.5B CPU models and are limited pilot evidence. Mock runs prove plumbing only. Known issues include Episodic normalization/importance, MEM1 compliance, AdaMem judge bias, MAB evidence gaps, AMA proxy scoring, prompt accounting, and incomplete label splits.
