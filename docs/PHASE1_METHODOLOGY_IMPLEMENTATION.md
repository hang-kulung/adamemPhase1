# AdaMem Phase 1: Methodology and Implementation

## 1. Methodology

### 1.1 Scope and objective

AdaMem Phase 1 is a comparative evaluation harness for three independent memory strategies: Flat RAG, Episodic memory with reflection, and MEM1. The implementation uses a shared task-first loop, a canonical session representation, benchmark-specific evaluators, replayed tool results, saved artifacts, and model-free label-dataset generation.

The implementation does not include an adaptive strategy selector or routing network. Those systems are outside Phase 1 and are not discussed as implemented components. The Read MLP, Write-Back MLP, and Importance Scorer datasets are described only as outputs derived from Phase 1 runs.

Primary implementation sources are `schema/task_session.py`, `agents/base.py`, `agents/rag/agent.py`, `agents/episodic/agent.py`, `agents/mem1/agent.py`, `runner/experiment_runner.py`, `evaluator/evaluator.py`, and `llm/model_registry.py`.

### 1.2 Experimental design

A benchmark loader converts source records into `TaskSession` objects containing ordered `Turn` objects. The runner executes each session once per seed and strategy. The normal run order is session, seed, and configured strategies. The development configurations normally set the strategy order to RAG, Episodic, and MEM1.

Each strategy receives an independent store and is reset before its run:

- RAG maintains a flat vector index and memory text store.
- Episodic maintains an in-memory SQLite episode database and reflection episodes.
- MEM1 maintains one private string working state.

Turn roles are:

| Role | Runner behavior | Scoring/write behavior |
|---|---|---|
| `ingest` | Calls `agent.observe(turn)` | Not scored; updates memory or creates an Episodic reflection. |
| `query` | Calls `retrieve(turn)`, then `generate(turn, context)` | Normally scored; no write-back. |
| `turn` | Legacy retrieve/generate/write lifecycle | Scored when it has an expected answer or requirements; writes after generation by default. |

The agent contract is in `agents/base.py`. Ingest/query behavior is tested in `tests/test_runner_roles.py`. Query turns do not change memory state, and RAG, Episodic, and MEM1 stores remain isolated.

Tool calls are never executed by the benchmark agents. `tools/replay.py` resolves a recorded tool-call ID to a fixed replay record and, in strict mode, raises an error when no record exists. This provides the same recorded tool result to each strategy.

Mock runs use `MockBackend` and deterministic hash embeddings. They validate loading, routing, logging, scoring dispatch, checkpoints, comparisons, and label generation. Mock runs do not measure model quality or real retrieval semantics. Real dev/smoke runs use the configured Transformers Qwen checkpoint and the BGE embedder.

### 1.3 Benchmarks and session construction

| Benchmark | What it evaluates | Session construction | Size actually present |
|---|---|---|---|
| LoCoMo | Conversational recall across temporal, multi-hop, open-domain and single-hop questions. | Consecutive LoCoMo dialogue sessions become ingest turns. Questions whose evidence is inside the window become query turns. | 0.5B dev: 3 windows, 21 questions per strategy. 1.5B RAG/Episodic run: 20 windows, 124 questions per strategy. 1.5B MEM1 contract pilot: 1 window, 24 ingest turns, 13 questions. |
| Custom AdaMem | Recall/use of graph memories, artifacts and task-specific information. | Each task is expanded into an independent episode containing the conversation prefix through `evaluation_turn`, followed by one query. | 0.5B pilot: 5 source sessions and 25 tasks, 25 scored evaluations per strategy. The main source has 50 sessions and 646 tasks, but the full main set was not used in the cited pilot. |
| MemoryAgentBench | Fact consolidation and conflict resolution. | Context text is sentence-packed into 4096 upstream-token chunks. Chunks are ingest turns and all selected questions follow as query turns. | 0.5B dev: 4 contexts, 10 questions per context, 40 questions per strategy. |
| AMA-Bench | Tool-output recall, input/output association, historical state tracking and state abstraction. | Recorded trajectory steps become ingest turns. Filtered A-D QA pairs become query turns. Tools are replayed only. | 0.5B CPU smoke: 1 TEXT2SQL episode, 11 ingest turns and 12 questions. |

These samples are not pooled as one benchmark population. Different LoCoMo runs contain different windows and questions.

### 1.4 Memory strategies

**Flat RAG.** `agents/rag/agent.py` stores each ingest observation independently. Real embeddings use `BAAI/bge-small-en-v1.5` with 384 normalized dimensions. FAISS `IndexFlatIP` is used when installed; otherwise, NumPy dot products implement cosine-style search. The default top-k is 5. Memory IDs are `rag_<turn_id>`, and each retrieved item retains source turn IDs. RAG does not consolidate or evict memories.

**Episodic memory.** `agents/episodic/agent.py` stores episodes in an in-memory SQLite table. Ordinary episodes have importance 5.0 and reflections have importance 6.0. These are fixed Phase 1 placeholders, not learned scores. Reflections are created every 5 stored turns by default. The reflection prompt summarizes the most recent 5 non-reflection episodes.

At retrieval, recency, relevance and importance are calculated for each candidate. Each component is min-max normalized across candidates for the current query. A component with zero range becomes all zeros. The weighted formula is:

`score = 0.34 * recency_norm + 0.33 * relevance_norm + 0.33 * importance_norm`

The default top-k is 5. The implementation and normalized components are covered by `tests/test_runner_roles.py`. Candidate-wise normalization and constant importance make the current Episodic results unsuitable for interpreting a learned Episodic ranker.

**MEM1 legacy.** `agents/mem1/agent.py` maintains one `_is_state` string. Ingest rewrites state and extracts the first nonempty `<IS>...</IS>` block. Failed or empty parsing retains the previous state. The legacy state cap is expressed as `is_state_max_tokens`, but `_cap()` uses whitespace words and keeps the newest configured words. The usual value is 512 words. Legacy query prompts request `<answer>...</answer>`, and query generation leaves state unchanged.

**MEM1 contract v1.1.** Contract mode is optional and registry-selected. `configs/mem1_contract.yaml` defines input/output tag order, schemas, validation rules and benchmark observation slots. The input order is `<user>`, `<tools>`, optional `<context>`, `<IS>`, and repeatable `<tool_result>`. The response must contain one new `<IS>` followed by exactly one `<tool_call>` or `<output>`.

Strict validation checks exactly one state, exactly one response alternative, exclusivity, order, valid tool-call JSON, forbidden/unknown tags, nesting, whitespace, nonempty state and closed tags. Lenient validation requires an extractable nonempty state. Missing, empty or duplicate `<IS>` does not update ingest state. Stray ingest tool calls are logged and never executed. Query tool calls set a format failure, are never executed and do not trigger retry. Generated query state is discarded. Implementation: `agents/mem1/contract.py`, `agents/mem1/agent.py`, `configs/mem1_contract.yaml`, and `tests/test_mem1_contract.py`.

### 1.5 Models and backbone configuration

The 0.5B dev/smoke runs use `Qwen/Qwen2.5-0.5B-Instruct`, CPU, float32 and greedy decoding. The custom AdaMem configuration also identifies this model as the same-backbone judge.

The 1.5B LoCoMo run uses `Qwen/Qwen2.5-1.5B-Instruct` on CPU with float32 for RAG and Episodic. A separate LoCoMo contract pilot routes the 1.5B base Instruct model to RAG, Episodic and MEM1 and uses the `base_instructed` profile. It is a format baseline, not tuned-MEM1 evidence.

The 7B templates in `configs/phase1_*_mem1_7b.yaml` specify CUDA, float16 and a registry file. The intended registry routes RAG, Episodic, hidden-state extraction and judging to the base model and MEM1 to a fine-tuned adapter. The adapter location is currently a placeholder. No tuned adapter, real 7B run or tuned-MEM1 gate result is present.

The real Qwen backend applies the tokenizer chat template and runs greedy generation when temperature is zero. Hidden states are extracted in a separate teacher-forced forward pass. The final-layer response-token hidden states are mean-pooled; the mock backend emits deterministic pseudo-random vectors of width 4096. The real hidden dimension is read from `model.config.hidden_size`, not hard-coded.

### 1.6 Evaluation metrics and comparison

Evaluation dispatch uses `turn.metadata["metric"]`:

| Benchmark | Primary metric | Diagnostics |
|---|---|---|
| LoCoMo | `v2_strict`: normalized stemmed token F1, threshold 0.5; date gold requires matching date and qualifier; abstention fails answerable questions. | Raw F1, lenient F1, content-hit/recall, abstention, answer length, date exact/anchor. |
| Custom AdaMem | Same-backbone judge `correct` and score 0–1. | Deterministic normalized exact match, judge JSON parse status, memory precision/recall proxy and staleness. |
| MAB | Normalized substring match against any answer alias. | Strict exact alias match and abstention. |
| AMA-Bench | `ama_proxy_v1`, a deterministic lexical/numeric diagnostic. | Exact match, numeric match, phrase containment, token F1, abstention and content hit. |

Scoring version names are `v2_strict`, `adamem_hybrid_v1`, `mab_match_v1`, and `ama_proxy_v1`. AMA proxy scores are not official AMA-Bench judge scores.

The comparison engine excludes failed runs, sorts by task-success rate first and mean answer accuracy second, and reports a tie when multiple strategies share the best pair. See `comparison/compare.py` and `tests/test_runner_roles.py`.

### 1.7 Analysis methods

LoCoMo analysis calculates Wilson 95% intervals, exact paired sign tests, evidence availability, evidence-conditioned reader skill, evidence-age buckets and a failure taxonomy. Confidence intervals and sign tests are per-question and optimistic where questions are correlated within windows.

MAB analysis calculates Wilson intervals and paired sign tests overall, by subset and by context length. Gold evidence positions and stale-answer annotations are unavailable, so evidence coverage and true stale-answer accuracy are not calculated.

AMA analysis calculates proxy success, token F1, abstention, question-type/domain summaries, paired sign tests and a failure taxonomy. Evidence availability is approximated from normalized gold-text recall in returned context/state at a 0.70 threshold.

AdaMem analysis reports judge accuracy, deterministic accuracy, parse failures, graph memory precision/recall proxies and staleness by source session, domain, memory category, difficulty and memory type.

These methods do not establish benchmark-wide ranking when sample sizes are small or questions within an episode/window are correlated.

### 1.8 Label datasets

The label generators run without model calls.

| Dataset | Unit and label | Split/limitations |
|---|---|---|
| Read MLP | One row per scored query. Label is the unique strategy with the best `(task_success, score)` pair. Equal best pairs are stored in `ties.csv` and excluded from training. One session-level row uses the comparison winner and features from the first scored turn. | Unique `group_id` values are split with 60/20/20 train/validation/test fractions using seed 1337. |
| Write-Back MLP | RAG/Episodic memories receive `USED_CORRECTLY`, `RETRIEVED_BUT_ANSWER_WRONG`, or `NOT_USED`. | `WRONG_STORE` is unavailable because stores never coexist. Highest retrieval weight and retrieval confidence are placeholders. |
| Importance Scorer | RAG/Episodic source memories receive 8 if retrieved later and used correctly, 5 if retrieved later but not used correctly, and 3 if never retrieved. `label_evidence_v1` is 8 for gold evidence and 3 otherwise. | Reflections and MEM1 records are excluded; benchmark evidence gaps remain. |

Definitions are in `labeling/read_mlp_labels.py`, `labeling/write_mlp_labels.py`, `labeling/importance_labels.py`, and `labeling/common.py`.

### 1.9 Reproducibility and validity controls

Configs freeze model, device, dtype, quantization, temperature, token limits, benchmark selection and seed. Development/smoke runs use seed 1337 and temperature 0. Benchmark manifests freeze LoCoMo windows, AdaMem source tasks, MAB context groups and AMA episodes.

The run ID includes benchmark, session, strategy, seed and an eight-character SHA-256 prefix derived from sorted-JSON config data. Registry mode also records registry, contract and prompt file hashes. Legacy mode does not pin external remote revisions. The hash therefore prevents some setup mixing but does not itself freeze a remote Hugging Face revision.

Known validity limitations are single-seed/small pilots, correlated questions, benchmark-specific metrics, AdaMem judge bias, MAB/AMA missing evidence annotations, Episodic score normalization and unverified tuned-MEM1 quality.

## 2. Implementation

### 2.1 Architecture and repository layout

Execution flow:

1. A benchmark loader reads source data and emits `TaskSession` objects.
2. The entry script loads YAML, model routing and the benchmark selection.
3. The runner processes each session/seed/strategy in independent agent state.
4. Ingest, query or legacy turn behavior invokes the appropriate agent methods.
5. Recorded tools are replayed; hidden states and evaluations are created.
6. Each turn is checkpointed and appended to run artifacts.
7. SQLite and label generators consume finalized run outputs.

| Directory | Role |
|---|---|
| `agents/` | Shared agent interface and RAG, Episodic, MEM1 implementations. |
| `benchmarks/` | Four benchmark loaders and source data. |
| `schema/` | Canonical `TaskSession` and `Turn` types. |
| `runner/` | Shared execution, checkpoint, aggregate and comparison loop. |
| `llm/` | Qwen/mock backends and model registry. |
| `tools/` | Deterministic replay. |
| `evaluator/` | Metric dispatch and benchmark scorers. |
| `comparison/` | Winner/tie engine. |
| `logging_/` | Raw JSON and checkpoint artifacts. |
| `labeling/` | Derived label datasets. |
| `scripts/` | Entry, analysis, rescoring and pre-flight scripts. |
| `configs/` | Frozen benchmark/model/contract configurations. |
| `experiments_*/` | Raw and processed run artifacts. |
| `datasets_*/` | Generated label data. |
| `db/` | SQLite indices. |

### 2.2 Canonical data model

`TaskSession` contains session ID, benchmark ID, task/reward type, turns, replay records, artifacts and metadata. `Turn` contains role, observation, expected answer, category, evidence turn IDs, tool-call IDs, metadata and optional score/write overrides.

Stable ID conventions include LoCoMo `D<session>_<turn>`/`q####`, AdaMem `<source>__<task>` and `<source>_T####`, MAB `C####`/`q####`, AMA `T####`/`q##_uuid`, RAG `rag_<turn>`, Episodic `epi_<turn>`/`refl_<turn>`, and MEM1 `is_state_<turn>`.

`TaskSession.validate()` rejects empty sessions, duplicate or unsafe turn IDs, unknown replay-call IDs, query evidence outside earlier ingest turns and scored queries without expected answers unless `allow_no_answer` is set.

### 2.3 Benchmark loaders and entry points

| Benchmark | Loader | Entry script | Evaluator |
|---|---|---|---|
| LoCoMo | `benchmarks/locomo.py` | `scripts/run_locomo.py` | `evaluator/locomo_metrics.py` |
| Custom AdaMem | `benchmarks/adamem.py` | `scripts/run_adamem.py` | `evaluator/adamem_metrics.py` |
| MemoryAgentBench | `benchmarks/memoryagentbench.py` | `scripts/run_mab.py` | `evaluator/mab_metrics.py` |
| AMA-Bench | `benchmarks/ama_bench.py` | `scripts/run_ama.py` | `evaluator/ama_metrics.py` |

LoCoMo builds W-consecutive dialogue windows, then keeps questions with evidence entirely inside the window. Categories 1–4 are included in the Phase 1 dev config and category 5 is excluded. The loader defaults to W=1, categories 1–4 and seed 1337, and can freeze a deterministic window sample or explicit session IDs.

Custom AdaMem expands a task into an independent prefix episode. It ingests conversation text and artifacts only through the task cutoff, validates required memory IDs and maps required memories to source turns. The 646-task main set is separate from the 25-task pilot subset.

MAB reads Parquet or JSON, filters FactConsolidation single-hop/multi-hop source labels and nominal context lengths, and packs upstream GPT-4o-mini encoding sentences into 4096-token chunks. It keeps answer aliases and supports explicit context/session selection. The saved dev run selected 4 contexts, 10 questions per context.

AMA loads JSONL trajectory episodes, filters domains and A-D question types, calculates serialized trajectory tokens with the cached 0.5B Qwen tokenizer and rejects episodes at or above 32768 tokens. The smoke config fixes episode `ama_text2sql_128` and disables the optional judge.

### 2.4 Agent implementations

| Agent | Ingest | Query | State |
|---|---|---|---|
| RAG | Store embedded observation. | Top-k embedding retrieval and answer generation. | Flat index/store. |
| Episodic | Store episode and possibly create reflection. | Weighted recency/relevance/importance retrieval. | In-memory SQLite. |
| MEM1 legacy | Rewrite `<IS>` state. | Retrieve state and produce `<answer>`. | One state string. |
| MEM1 contract | Build, validate and log contract input/output. | Generate `<output>` or a tool-call failure. | One state string plus strict/lenient diagnostics. |

### 2.5 LLM and model registry

`llm/qwen_wrapper.py` provides real and mock backends. `llm/model_registry.py` loads optional `models_file` routing for RAG, Episodic, MEM1, hidden states and judge. Without a registry, the runner preserves one shared legacy backend.

Adapter loading requires PEFT and a base backend. For a base handle, the adapter is disabled during hidden-state extraction. A merged model can be loaded through the same registry path. Real 7B tuned weights are not configured.

The contract files are `configs/mem1_contract.yaml`, `configs/mem1_models.yaml`, `agents/mem1/prompts/instruction_base.md`, `agents/mem1/prompts/instruction_tuned.md`, and `agents/mem1/prompts/ingest_user.txt`. Registry metadata records file hashes and model/profile keys in run `config.json` data.

### 2.6 Runner, artifacts and resume

The runner saves per-run:

| Artifact | Content |
|---|---|
| `config.json` | Effective config, experiment ID, seed, strategy and session metadata. |
| `status.json` | RUNNING, EVALUATED or FAILED. |
| `conversation.json` | Prompt, raw response, turn metadata, score and strategy diagnostics. |
| `retrieval.json` | Query, retrieved items, ranks/scores and source IDs. |
| `writes.json` | Memory writes and state/update lineage. |
| `evaluation.json` | Turn-level benchmark evaluation. |
| `metrics.json` | Aggregate success, accuracy, categories, format and timing. |
| `timings.json` | Retrieval, generation, write and total turn timing. |
| `tool_replay.json` | Recorded replay calls. |
| `memory_state.json`, `memory_dump/` | Exported strategy state. |
| `checkpoints/` | Atomic turn payload and `complete.json` markers. |
| `hidden_states/` | Hidden-state vectors and manifest. |

The shared runner supports resume by checking the stored experiment ID and only rebuilding from contiguous complete turn checkpoints. An existing evaluated run is reused if its experiment ID matches. MAB additionally validates selection manifest consistency. Raw artifacts are authoritative; SQLite is an index.

### 2.7 Evaluator and comparison signatures

- `score_locomo(category_id, response, gold, success_f1=0.5)`
- `score_adamem(turn, response, llm, judge_model)`
- `score_mab(turn, response)`
- `score_ama(response, gold, ama_type=None)`
- `evaluate_turn(session, turn, response, llm, params=None)`
- `compare_strategies(session_id, results)`

Answer extraction accepts `<output>`, `<answer>` and legacy text; it removes `<IS>` from fallback answer text. Rescoring keeps original LoCoMo JSON files as `_v1` backups the first time and can rebuild comparisons, labels and SQLite indices.

### 2.8 Analysis and label scripts

| Script | Purpose |
|---|---|
| `scripts/analyze_locomo.py` | Coverage, reader skill, failure taxonomy, categories, evidence age and paired tests. |
| `scripts/rescore_locomo.py` | Offline current LoCoMo rescoring and optional dataset/index rebuild. |
| `scripts/summarize_locomo.py` | LoCoMo summary report. |
| `scripts/analyze_adamem.py` | AdaMem judge/deterministic/retrieval/staleness report. |
| `scripts/analyze_mab.py` / `summarize_mab.py` | MAB success and context/subset summaries. |
| `scripts/analyze_ama.py` | AMA proxy, domain/type, evidence proxy and paired report. |
| `scripts/judge_ama.py` | Optional AMA judge workflow. |
| `labeling/read_mlp_labels.py` | Read/strategy labels. |
| `labeling/write_mlp_labels.py` | Memory write lineage labels. |
| `labeling/importance_labels.py` | Hidden-state importance labels. |

### 2.9 Configuration, environment and verification

Primary configurations are `configs/phase1_locomo_dev.yaml`, `configs/phase1_adamem_dev.yaml`, `configs/phase1_mab_dev.yaml`, `configs/phase1_ama_cpu_smoke.yaml`, and the isolated 1.5B/7B pilot configs.

Mock entry examples are:

```bash
python scripts/run_locomo.py --config configs/phase1_locomo_dev.yaml --mock --num-windows 1
python scripts/run_adamem.py --config configs/phase1_adamem_dev.yaml --mock --subset pilot
python scripts/run_mab.py --config configs/phase1_mab_dev.yaml --mock --num-contexts 1
python scripts/run_ama.py --config configs/phase1_ama_dev.yaml --mock --num-episodes 1
```

Real pilot runs exist in:

- `experiments_locomo_dev/`: 0.5B, 3 windows, 21 questions per strategy.
- `experiments_locomo_15b/`: 1.5B RAG/Episodic, 20 windows, 124 questions per strategy.
- `experiments_locomo_mem1_15b_pilot/`: 1.5B untuned Instruct contract pilot, 1 window, 13 questions.
- `experiments_adamem_dev/`: 0.5B, 25 tasks per strategy.
- `experiments_mab_dev/`: 0.5B, 4 contexts, 40 questions per strategy.
- `experiments_ama_cpu_smoke/`: 0.5B, 1 episode, 12 questions per strategy.

The 1.5B contract pilot was strict-format-compliant on 1/24 ingest writes and 0/13 query turns. Its state degraded to generic text or JSON fragments and it scored 0/13 answers. It demonstrates implementation of contract routing/logging but not tuned MEM1 quality.

The MAB and AMA real smoke runs use 0.5B CPU. MAB used 4 contexts and scored RAG 11/40, Episodic 10/40 and MEM1 3/40. AMA used one episode and all 3 strategies scored zero proxy success; MEM1 abstained on 12/12 because its saved state was empty.

The full test suite completed with 65 passed tests and 13 subtests passed. It covers benchmark loaders, strict scoring, runner roles, contract parsing/validation, model routing, prompt hooks and label behavior.

Main unresolved implementation limitations are tuned-MEM1 weight availability, Episodic constant importance/min-max retrieval, AdaMem same-backbone judge bias, MAB/AMA evidence annotation gaps, tiny correlated pilot samples, sparse or missing validation/test partitions in small label sets, placeholder label features and unverified historical CPU/GPU hardware details.
