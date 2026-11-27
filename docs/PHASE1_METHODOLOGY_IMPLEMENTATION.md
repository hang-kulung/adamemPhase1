# AdaMem Phase 1: Methodology and Implementation

## 1. Methodology

### 1.1 Scope and objective

AdaMem Phase 1 implemented a common evaluation-run pipeline for comparing three independent memory strategies: Flat RAG, Episodic memory with periodic reflection, and MEM1. The pipeline adapted four benchmark families to a common session/turn representation, ran each strategy separately over the same selected task sessions, saved prompts and outputs, evaluated answers with benchmark-specific metrics, and compared the resulting strategy scores. Relevant source files include [`schema/task_session.py`](../schema/task_session.py), [`runner/experiment_runner.py`](../runner/experiment_runner.py), and [`evaluator/evaluator.py`](../evaluator/evaluator.py).

The Phase 1 label generators produce Read MLP, Write-Back MLP, and Importance Scorer datasets as **outputs derived from saved runs**. They are not evaluation strategies in this report. The adaptive selector, router, their architectures or training, and heterogeneous-session evaluation are outside scope.

### 1.2 Experimental design

Each benchmark loader emitted one or more `TaskSession` objects. For every session, seed, and configured strategy, the runner constructed an agent, reset its state, processed the ordered turns, evaluated scored turns, and saved run artifacts. The execution order is session, then seed, then the configured strategy order; the development configs normally list `rag`, `episodic`, and `mem1`. This order matters for timing because the runner caches ingest hidden states between strategy runs within a session. See [`run_phase1`](../runner/experiment_runner.py) and [`run_single`](../runner/experiment_runner.py).

Stores are independent. The RAG index, Episodic SQLite store, and MEM1 `_is_state` are initialized per strategy run, then reset before execution. No strategy reads another strategy's memory. This isolates each strategy's memory behavior but does not model concurrent heterogeneous memory stores.

Turn roles define the loop:

| Role | Pipeline behavior | Scoring and writes |
|---|---|---|
| `ingest` | Calls `agent.observe(turn)`; no ordinary answer is requested. | Not scored. Stores observations, rewrites MEM1 state, and may trigger an Episodic reflection. |
| `query` | Calls `retrieve(turn)` and then `generate(turn, context)`. | Scored when the turn has an answer. Does not write back. |
| `turn` | Legacy retrieve, generate, and optional write lifecycle. | Scored when an expected answer or requirements are supplied; writes after the generated answer by default. |

The shared base interface and role properties are defined in [`agents/base.py`](../agents/base.py) and [`schema/task_session.py`](../schema/task_session.py). Questions following an ingest block see the accumulated state for that agent. Query turns do not update any strategy's memory.

Benchmark-provided tool calls are replayed from recorded `ToolReplayRecord` values. `ToolReplayer` returns the recorded output, records calls and timing, and raises in strict mode when a requested call has no recorded result. No live external tool is invoked. This deterministic replay makes the recorded tool outcome identical across strategies for a given session. See [`tools/replay.py`](../tools/replay.py) and the runner's query path in [`runner/experiment_runner.py`](../runner/experiment_runner.py).

Mock and real inference are distinct. Standard `--mock` runs use `MockBackend` and hash embeddings; they test loader, routing, logging, scoring dispatch, and artifact plumbing, not answer quality. Real dev/smoke runs use the configured Transformers Qwen checkpoint and BGE embeddings. The 7B mock integration runs are also not real 7B results. Further, the standalone MEM1 pre-flight uses a purpose-built compliant mock responder, whereas normal `--mock` integration responses are unformatted placeholders; their format outcomes are not interchangeable. See [`llm/qwen_wrapper.py`](../llm/qwen_wrapper.py), [`scripts/preflight_mem1.py`](../scripts/preflight_mem1.py), and the mock artifacts listed in Section 2.9.

### 1.3 Benchmarks and session construction

| Benchmark | What it tests in this Phase 1 integration | Session construction | Real sample actually present on disk |
|---|---|---|---|
| LoCoMo | Conversational factual recall, including temporal, multi-hop, open-domain, and single-hop questions when evidence fits the selected window. | A window of consecutive dialogue sessions becomes ordered ingest turns; only questions whose evidence is inside the window become query turns. | 0.5B run: 3 windows and 21 questions per strategy. Separate 1.5B RAG/Episodic run: 20 windows and 124 questions per strategy. Separate 1.5B contract pilot: 1 window, 24 ingest turns, and 13 questions. Evidence: [0.5B manifest](../experiments_locomo_dev/locomo_window_manifest.json), [1.5B manifest](../experiments_locomo_15b/locomo_window_manifest.json), [contract-pilot manifest](../experiments_locomo_mem1_15b_pilot/locomo_window_manifest.json). |
| Custom AdaMem | Recall and use of graph memories, artifacts, dialogue facts, and task-specific required/distractor memories. | Every task is expanded into a separate episode containing the conversation prefix up through its `evaluation_turn`, followed by one query. Artifact references are included as static text once per task episode. | 0.5B pilot: 5 source sessions, 25 tasks, and 25 scored tasks per strategy. Source corpus: 50 session JSON files and 646 tasks; the full main set was not run in the cited dev pilot. Evidence: [pilot manifest](../experiments_adamem_dev/adamem_task_manifest.json). |
| MemoryAgentBench (MAB) | FactConsolidation Conflict_Resolution, with single-hop and multi-hop subsets at nominal 6K and 32K contexts. | Context is sentence-split and packed into upstream-tokenized chunks; each chunk is an ingest turn and all selected questions follow as query turns. | 0.5B dev: 4 sessions representing 2 unique context bodies, with 10 questions per context/subset session; 40 questions per strategy. Evidence: [MAB manifest](../experiments_mab_dev/mab_context_manifest.json). |
| AMA-Bench | Recall, input/output association, historical tool-output tracking, and structured tool-I/O consolidation over stored trajectories. | Each episode's serialized action/observation trajectory becomes ingest turns; filtered A-D QA pairs become query turns. Recorded trajectory data is used; there is no live tool execution. | 0.5B CPU smoke: 1 TEXT2SQL episode, 11 ingest turns, and 12 questions. The 20-episode configuration is separate; its mock run is not performance evidence. Evidence: [smoke manifest](../experiments_ama_cpu_smoke/ama_episode_manifest.json). |

The session and question counts above are from saved manifests and run outputs, not planned config sizes. In particular, the single-window LoCoMo pilots contain a different question subset from the 20-window run; these samples should not be pooled as though they were the same evaluation.

### 1.4 Memory strategies as evaluated

**Flat RAG.** Each ingest observation is stored as its own memory with a stable `rag_<turn_id>` ID and source-turn ID. The real embedding implementation uses `BAAI/bge-small-en-v1.5`, 384-dimensional normalized vectors, and dot-product search over normalized embeddings. FAISS `IndexFlatIP` is used when FAISS is installed; otherwise a NumPy matrix multiplication and sort provide the fallback. Retrieval returns up to `top_k=5` by default. No consolidation or eviction occurs. The implementation and configured settings are in [`agents/rag/agent.py`](../agents/rag/agent.py), [`configs/phase1_locomo_dev.yaml`](../configs/phase1_locomo_dev.yaml), and the other benchmark dev configs.

**Episodic memory with reflection.** An ingest observation is inserted into an in-memory SQLite episode table. At the configured interval, the model summarizes the most recent non-reflection episodes into a reflection, which is stored as another retrievable episode. The default and development interval is 5 stored episodes; ordinary episode importance is the constant 5.0 and reflection importance is 6.0. Neither value is learned in Phase 1.

For each query, the implementation computes relevance as the dot product between the query embedding and the stored episode embedding, recency as `1 - (max_turn_index - turn_index) / (max_turn_index + 1)`, and importance as the stored value divided by 10. It min-max normalizes each component **over the current candidate set for that query**, then scores each episode as `w_recency * recency_norm + w_relevance * relevance_norm + w_importance * importance_norm`. If a component's candidate values have zero range, its normalized values are all set to 0. The defaults are recency 0.34, relevance 0.33, importance 0.33; top-k defaults to 5. Exact implementation: [`agents/episodic/agent.py`](../agents/episodic/agent.py), with a regression test for normalized component scores in [`tests/test_runner_roles.py`](../tests/test_runner_roles.py).

This scoring method has a known interpretive limitation: candidate-wise min-max scaling changes with each query and the importance component is based on two fixed constants. Results should not be described as measuring a trained importance function or a validated Episodic ranker.

**MEM1, legacy mode.** Legacy mode maintains one string state. Ingest asks the model to rewrite state and extracts `<IS>...</IS>`; a missing or empty first extracted block leaves the prior state unchanged. Despite the configuration field name `is_state_max_tokens`, legacy `_cap()` splits on whitespace and keeps the last configured **words**; the usual configured value is 512. The legacy query prompt requests `<answer>...</answer>`, and query generation does not update the state. The existing prompt path remains the default without a model registry. See [`agents/mem1/agent.py`](../agents/mem1/agent.py), [`agents/prompts.py`](../agents/prompts.py), and [`tests/test_prompt_hooks.py`](../tests/test_prompt_hooks.py).

**MEM1, contract v1.1 mode.** An optional `models_file` selects contract mode, the contract YAML, and a prompt profile. The input builder reads the configured tag order; the two profiles share the same body, parser, and validator. Contract responses are required to contain one new `<IS>` followed by exactly one `<tool_call>` or `<output>`. `<tool_call>` JSON is schema-checked. Strict validation checks counts, exclusivity, order, forbidden/unknown tags, nesting, whitespace, nonempty state, well-formed tags, and tool-call JSON. Lenient validation means that a nonempty configured state tag can be extracted.

On ingest, model-generated tool calls are logged but never executed. The state-update code uses exactly one nonempty `<IS>` as its update condition; a missing, empty, or duplicate state does not update state. A strict-format failure for a different reason can still update the state if that one nonempty state is present. At query time, generated state is recorded but not committed; a tool call makes the query format-invalid, is never executed, and does not trigger a retry (`retry_used` remains false). See [`agents/mem1/contract.py`](../agents/mem1/contract.py), [`agents/mem1/agent.py`](../agents/mem1/agent.py), [`configs/mem1_contract.yaml`](../configs/mem1_contract.yaml), and [`tests/test_mem1_contract.py`](../tests/test_mem1_contract.py).

### 1.5 Models and backbone configuration

| Stage/run | Model and routing | Execution setting / status |
|---|---|---|
| Original benchmark dev/smoke | Qwen2.5-0.5B-Instruct for RAG, Episodic, and legacy MEM1. Custom AdaMem uses the same backbone for its judge. | CPU, float32, temperature 0 in the saved dev/smoke configs. See the benchmark config and each run's `config.json`. |
| LoCoMo RAG/Episodic scale pilot | Qwen2.5-1.5B-Instruct for RAG and Episodic; MEM1 was not included in this 20-window run. | CPU, float32. Saved in `experiments_locomo_15b/`. |
| LoCoMo MEM1 contract pilot | Qwen2.5-1.5B-Instruct routed to all three agents in that pilot registry; MEM1 used `base_instructed`, not tuned weights. | CPU, float32; contract v1.1. Saved in `experiments_locomo_mem1_15b_pilot/`. |
| Planned 7B contract setup | Registry config selects base `Qwen/Qwen2.5-7B` for RAG/Episodic, hidden states, and judge, and a tuned adapter key for MEM1. | 7B CUDA/float16 configs are templates. The adapter path is still a placeholder; no real 7B run or tuned-weight gate result exists. See [`configs/mem1_models.yaml`](../configs/mem1_models.yaml) and [`configs/phase1_locomo_mem1_7b.yaml`](../configs/phase1_locomo_mem1_7b.yaml). |

The real Qwen backend uses the configured Transformers model and tokenizer; a string prompt is wrapped as one user message, while a list of role/content messages is passed through the tokenizer's chat template. Model registry mode routes each strategy, hidden-state extraction, and judge through configured role keys. For an adapter, the registry loads PEFT on the base backend and creates a base handle that disables the adapter; this is the intended route for base-model hidden states while MEM1 uses adapter weights. The code exists, but no tuned adapter weights are configured for a real run. See [`llm/qwen_wrapper.py`](../llm/qwen_wrapper.py) and [`llm/model_registry.py`](../llm/model_registry.py).

Hidden-state width is read from the loaded model configuration, not hard-coded. The real backend performs a teacher-forced forward pass over the chat-rendered prompt plus response, selects final-layer response-token hidden states, and mean-pools them into one vector. The mock backend instead emits a deterministic pseudo-random vector of width 4096. Saved real 0.5B label metadata reports width 896; that is an observed checkpoint dimension, not a universal Phase 1 constant. See [`llm/qwen_wrapper.py`](../llm/qwen_wrapper.py), for example [`datasets_locomo_dev/importance_scorer/metadata.json`](../datasets_locomo_dev/importance_scorer/metadata.json).

### 1.6 Evaluation metrics and strategy comparison

Evaluation dispatch is by `turn.metadata["metric"]` in [`evaluator/evaluator.py`](../evaluator/evaluator.py). The benchmark-specific primary measures and diagnostics are:

| Benchmark | Primary task-success / accuracy rule | Additional diagnostics and version |
|---|---|---|
| LoCoMo | `v2_strict`: stemmed token F1 with default success threshold 0.5, except short date-gold answers require matching date and qualifier; abstentions fail answerable questions. Category 1 uses multi-part F1; category 3 uses the gold text before the first semicolon; adversarial category 5 tests abstention. | Raw F1 retained; lenient F1 verdict, content hit/recall, abstention, answer length, date exact/anchor diagnostics. Version `v2_strict`; Porter stemming is recorded as `nltk_porter` when NLTK is available. See [`evaluator/locomo_metrics.py`](../evaluator/locomo_metrics.py). |
| Custom AdaMem | Primary task success and score are returned by a Qwen judge prompted to grade semantic correctness and completeness. The deterministic diagnostic is exact equality after NFKC, lowercase, punctuation-to-space normalization, article removal, and whitespace normalization, against the expected answer or one of its short-answer variants. | Judge JSON correctness, judge score, deterministic match, graph memory precision/recall mapping, and staleness. Version `adamem_hybrid_v1`. Judge prompt and parser: [`evaluator/adamem_metrics.py`](../evaluator/adamem_metrics.py). |
| MAB | Normalize lowercase text, remove ASCII punctuation and `a/an/the`, then accept if any normalized gold alias is a substring of the prediction. | Strict alias equality, abstention, and stale-answer diagnostic only when old-answer metadata is supplied. Version `mab_match_v1`. See [`evaluator/mab_metrics.py`](../evaluator/mab_metrics.py). |
| AMA-Bench | `ama_proxy_v1`: standalone numeric golds require numeric equivalence; other answers pass at token F1 >= 0.5 or, for golds up to 5 tokens, normalized phrase containment. Abstentions fail. | Exact, numeric, phrase containment, token F1, content-hit and abstention. This deterministic lexical proxy is not the official AMA judge score. See [`evaluator/ama_metrics.py`](../evaluator/ama_metrics.py). |

The comparison engine excludes failed runs, ranks by task-success rate first and mean answer accuracy second, and returns a tie when multiple strategies share the best pair. It does not silently break a tie by strategy order. See [`comparison/compare.py`](../comparison/compare.py).

### 1.7 Analysis methods and their limits

The analysis scripts read saved artifacts and do not call models.

- LoCoMo analysis reports per-question Wilson 95% intervals, paired two-sided exact sign tests on discordant question outcomes, categories, a six-class failure taxonomy, evidence availability, evidence-conditioned reader skill, and evidence-age buckets (`recent`, `middle`, `old`, `no_evidence`). Evidence age is the normalized distance of the latest gold evidence turn from the end of the ingest sequence. For RAG/Episodic, evidence availability is based on retrieved source-turn IDs; for MEM1, it is a gold-text overlap proxy because MEM1 has no source IDs. See [`scripts/analyze_locomo.py`](../scripts/analyze_locomo.py).
- MAB analysis reports Wilson 95% intervals, paired sign tests, and summaries by FactConsolidation subset and nominal context length. It explicitly omits evidence coverage and stale-answer correctness because the selected dataset lacks the necessary annotations. See [`scripts/analyze_mab.py`](../scripts/analyze_mab.py).
- AMA analysis reports per-question-type/domain summaries, an approximate gold-text-in-context availability proxy at token recall 0.70, a failure taxonomy, and paired exact sign tests. It does not report a confidence interval in this analysis script. The evidence proxy is not annotated evidence. See [`scripts/analyze_ama.py`](../scripts/analyze_ama.py).
- Custom AdaMem analysis groups by source session, domain, memory category, difficulty, schema version, session tier, content format, and memory type; it reports judge parse failures, deterministic accuracy, memory precision/recall mapping, and staleness. It does not implement a paired significance test or confidence interval. See [`scripts/analyze_adamem.py`](../scripts/analyze_adamem.py).

Question-level intervals and paired tests do not account for correlation among questions from one LoCoMo window, MAB context, AdaMem source conversation, or AMA episode. These methods are descriptive on the small pilots. Coverage x reader-skill decompositions depend on imperfect evidence proxies for MEM1 and AMA; custom AdaMem's MEM1 graph mapping is also text-overlap based. They must not be interpreted as gold evidence retrieval for those methods.

### 1.8 Label datasets as a by-product

All three label generators consume saved run artifacts without model calls. Their generated datasets are Phase 1 outputs only.

| Dataset | Unit and label | Split and known gaps |
|---|---|---|
| Read MLP | Per scored query: label is the strategy with the unique best `(task_success, answer_accuracy)` tuple. Ties are retained in `ties.csv` and excluded from `train.csv`. A separate session row uses the comparison winner and features from the first scored turn. | `assign_splits` shuffles unique `group_id` values (conversation/source conversation) using seed 1337 and assigns nominal 60/20/20 train/validation/test fractions. Small pilot group counts can leave validation or test absent. Some features are fixed placeholders. |
| Write-Back MLP | RAG/Episodic memory record: `USED_CORRECTLY` if retrieved later and used in any correct later answer; `RETRIEVED_BUT_ANSWER_WRONG` if retrieved later but no later correct answer used it; `NOT_USED` if never retrieved later (separate output file). `evidence_used_correctly` is a stricter supporting field requiring the memory source to be gold evidence for that same successful query. | Same group-level split. `WRONG_STORE` is not observable because strategy stores are independent. `highest_retrieval_weight` and `retrieval_confidence` are null placeholders in write rows; feature-level `recency_bias`, `retrieval_confidence`, and `proxy_reward` are also emitted as zero placeholders. |
| Importance Scorer | RAG/Episodic non-reflection source memory: label 8 if retrieved later and used in a correct answer, 5 if retrieved later but not used correctly, and 3 if never retrieved later. A parallel `label_evidence_v1` is 8 for a source turn cited as gold evidence and 3 otherwise. | Same group-level split. Reflection rows are skipped; MEM1 has no gated memory-write record and is excluded. Evidence labels are unavailable or uninformative for benchmarks without gold evidence-turn annotations. |

Definitions and split logic are in [`labeling/read_mlp_labels.py`](../labeling/read_mlp_labels.py), [`labeling/write_mlp_labels.py`](../labeling/write_mlp_labels.py), [`labeling/importance_labels.py`](../labeling/importance_labels.py), and [`labeling/common.py`](../labeling/common.py). The group split exists in code; its weakness is the small number of independent groups in some pilots, not an absence of a split implementation.

### 1.9 Reproducibility and validity controls

Configs freeze model ID, device, dtype, quantization, generation temperature/token cap, benchmark selection, seed, agent parameters, and output roots. Development configs use seed 1337 and greedy decoding (`temperature: 0.0`). Benchmark manifests freeze selected LoCoMo windows, AdaMem tasks/source hashes, MAB context groups, and AMA episodes/source hashes. Query turns do not write back; tool outputs are deterministic replays; agents are independent; and completed artifacts retain prompts, raw responses, evaluations, and timings.

Each run ID includes benchmark, session, strategy, seed, and an eight-character SHA-256 prefix derived from the sorted-JSON in-memory config. Registry mode first attaches model registry metadata, including model-file content and SHA-256 hashes for the models file, contract, prompt profiles, and ingest text. Local checkpoint fingerprints are computed where available; remote model IDs without a supplied hash may have no checkpoint SHA. Legacy mode without `models_file` does not automatically hash external model or prompt file contents. The hash does not pin a remote model revision or replace the benchmark selection manifest. See [`llm/model_registry.py`](../llm/model_registry.py), the benchmark run scripts, and saved `config.json` files.

Validity limits include small and correlated samples, one seed in the cited real runs, differing benchmark-specific metrics, self-backbone judging on custom AdaMem, nonofficial proxy scoring on AMA, incomplete evidence annotations on MAB/AMA, Episodic normalization/importance concerns, and severe MEM1 format/compression problems on untuned models. No real 7B tuned-MEM1 run is present.

## 2. Implementation

### 2.1 System architecture and repository layout

The pipeline data flow is:

1. A benchmark loader reads source data and builds canonical sessions.
2. The benchmark entry script reads YAML, optionally loads model routing, and selects sessions.
3. For each session/seed/strategy, the runner creates and resets an independent agent.
4. `ingest` calls `observe`; `query` calls `retrieve` and `generate`; legacy `turn` may also write after generation.
5. Recorded tools are replayed; response hidden states and evaluations are computed.
6. Each turn is checkpointed and appended to run artifacts; the session's strategy scores are compared.
7. SQLite indexes the artifacts and the three label generators emit derived datasets.

| Directory | Phase 1 responsibility |
|---|---|
| `agents/` | Shared agent records/interface and RAG, Episodic, MEM1 implementations. |
| `benchmarks/` | LoCoMo, custom AdaMem, MAB, AMA loader/adapters and source data. |
| `schema/` | Canonical `TaskSession`, `Turn`, and tool-replay record types. |
| `runner/` | Session/seed/strategy run loop, evaluation dispatch, checkpoints, resume and aggregate metrics. |
| `llm/` | Transformers Qwen, MockBackend, and optional model-registry routing. |
| `tools/` | Deterministic recorded tool replay. |
| `evaluator/` | Generic dispatch and benchmark-specific scorers. |
| `comparison/` | Winner/tie rule. |
| `logging_/` | Artifact writer and output files. |
| `labeling/` | Model-free derived label datasets. |
| `scripts/` | Benchmark entrypoints, analysis, rescoring, summarization and pre-flight. |
| `configs/` | Development, smoke, pilot, and isolated contract/model configs. |
| `experiments_*/` | Raw/processed runs, manifests and analysis outputs. |
| `datasets_*/` | Generated label datasets. |
| `db/` | SQLite indexes over run artifacts; not the source of truth. |

### 2.2 Canonical data model

`TaskSession` groups a benchmark ID, task/reward type, ordered turns, tool replay records, optional artifacts, and metadata. `Turn` contains `turn_id`, role, observation, optional task/expected answer/category, gold evidence turn IDs, available tool-call IDs, metadata, and optional scoring/write overrides. See [`schema/task_session.py`](../schema/task_session.py).

`TaskSession.validate()` rejects empty sessions, duplicate or unsafe turn IDs, calls to missing replay records, query evidence that does not point to an earlier ingest/turn, and queries without an expected answer unless `allow_no_answer` is set. It does not validate every benchmark-specific metadata field; loaders perform those checks.

ID conventions include LoCoMo `D<session>_<turn>` and `q####`, custom AdaMem `<source_session>__<task_id>` with source turn IDs `<session>_T####` and query ID `Q_<task_id>`, MAB chunk IDs `C####` and query IDs `q####`, and AMA trajectory IDs `T####` plus query IDs containing the question UUID prefix. Memory IDs are `rag_<turn_id>`, `epi_<turn_id>`, `refl_<turn_id>`, and MEM1 `is_state_<turn_id>`.

### 2.3 Benchmark loaders and entry points

| Benchmark | Loader and entry point | Evaluator | Development/smoke selection |
|---|---|---|---|
| LoCoMo | [`load_locomo`](../benchmarks/locomo.py); [`run_locomo.py`](../scripts/run_locomo.py) | [`score_locomo`](../evaluator/locomo_metrics.py) via evaluator dispatch | W=1, categories 1-4, conversation `conv-26`, 3 windows, at least 3 questions/window, seed 1337. |
| Custom AdaMem | [`load_adamem`](../benchmarks/adamem.py); [`run_adamem.py`](../scripts/run_adamem.py) | [`score_adamem`](../evaluator/adamem_metrics.py) | `pilot` subset, all 5 pilot source sessions, each task expanded as its own conversation-prefix/query episode. |
| MAB | [`load_mab`](../benchmarks/memoryagentbench.py); [`run_mab.py`](../scripts/run_mab.py) | [`score_mab`](../evaluator/mab_metrics.py) | `Conflict_Resolution.parquet`, subsets `fc_sh`/`fc_mh`, nominal 6000/32000 contexts, 4096-token chunks, up to 10 questions/context. |
| AMA-Bench | [`load_ama`](../benchmarks/ama_bench.py); [`run_ama.py`](../scripts/run_ama.py) | [`score_ama`](../evaluator/ama_metrics.py) | CPU smoke fixes one episode ID; smoke config selects TEXT2SQL/WEB, A-D questions and a 32768-token cap. |

**LoCoMo.** [`benchmarks/locomo.py`](../benchmarks/locomo.py) validates dialogue IDs against session/turn position, converts dialogue to ingest text (including image captions where available), parses evidence IDs, and excludes questions whose evidence is missing or outside the selected window. It filters windows by `min_questions`, then uses explicit `session_ids` or deterministic seeded sampling. The manifest records window/session counts and per-window question categories. The development config selects 3 windows from `conv-26`; the 1.5B scale config selects 20 windows across conversations, both with W=1 and seed 1337. These actual selections are recorded in the corresponding experiment manifests.

**Custom AdaMem.** [`benchmarks/adamem.py`](../benchmarks/adamem.py) loads either `sessions/` (main) or `pilot_sessions/` (pilot), resolves artifact references within the benchmark data root, and expands every task into an independent task-prefix episode. The prefix ends at the task's configured `evaluation_turn`; the one query asks its benchmark question. Tool-speaker observations are static textual input. The source tree has 50 main session JSON files and 646 tasks; the cited saved dev run uses the distinct pilot data (5 source sessions, 25 tasks), recorded in its manifest.

**MemoryAgentBench.** [`benchmarks/memoryagentbench.py`](../benchmarks/memoryagentbench.py) reads the Conflict_Resolution split in JSON or Parquet form. It parses the source subset/context-length labels, tokenizes with `tiktoken`'s `gpt-4o-mini` encoding, and uses NLTK sentence splitting to pack chunks up to the configured 4096-token budget (an individual long sentence is left intact). All queries follow all chunks. Each QA's answer list is preserved as aliases; selection samples unique context bodies so shared single-hop/multi-hop rows stay together. The saved dev manifest contains 4 subset/length sessions for 2 unique contexts.

**AMA-Bench.** [`benchmarks/ama_bench.py`](../benchmarks/ama_bench.py) reads JSONL episodes, filters requested domains and A-D question types, counts the serialized task-plus-action/observation trajectory using the locally cached `Qwen/Qwen2.5-0.5B-Instruct` tokenizer, and filters episodes strictly below `max_total_tokens`. It then builds one ingest turn per trajectory step and query turns for selected QA pairs. The token-cap tokenizer remains the 0.5B tokenizer even in configs that specify larger answer models. The smoke config uses an explicit episode ID, so it is deterministic and does not sample a new episode.

### 2.4 Agent implementations

| Agent | Ingest / `observe` | Query / `retrieve` and `generate` | Persisted state |
|---|---|---|---|
| RAG | Embed and store each observation; no LLM call during ingest. | Embed question, retrieve top-k vector memories, pass joined text to query prompt, generate answer. | Per-agent flat index, text store, source-turn map; export writes vectors and store metadata. |
| Episodic | Insert each observation into SQLite with embedding and importance; generate/store a reflection every configured N episodes. | Score every stored episode by normalized recency/relevance/importance, sort descending and join top-k content into query prompt. | Per-agent SQLite episode database; reflections track source episodes/turns. |
| MEM1 legacy | Build legacy prompt from current state and observation; parse/cap the new state. | Retrieve the single current state and ask for `<answer>`; query leaves state unchanged. | One string state, exported in `state.json` / memory snapshots. |
| MEM1 contract v1.1 | Build YAML-driven user/tools/context/state/tool-result input, add selected system profile, generate, validate and record state/diagnostics. | Build contract query input with question/tools/state; parse `<output>`; log but discard generated state. Tool calls are failures without execution or retry. | One string state plus diagnostics, raw continuation, messages, profile/model keys, and state-before/after fields. |

The common lifecycle is defined in [`agents/base.py`](../agents/base.py). RAG and Episodic use shared query prompt helpers in [`agents/prompts.py`](../agents/prompts.py); contract-mode MEM1 uses role-tagged prompt messages generated by [`agents/mem1/contract.py`](../agents/mem1/contract.py).

### 2.5 LLM layer, model registry and MEM1 contract

`LLMBackend` defines `generate(prompt, max_new_tokens, temperature)` and `extract_hidden_state(prompt, response, layer_index)`. `QwenBackend` loads an AutoTokenizer and AutoModelForCausalLM, applies the tokenizer chat template, generates with greedy decoding when temperature is zero, and teacher-forces the response for hidden-state extraction. `MockBackend` has no weights/network dependency and emits deterministic prompt-hash placeholder text and deterministic pseudo-random hidden vectors. Implementation: [`llm/qwen_wrapper.py`](../llm/qwen_wrapper.py).

Optional per-agent routing is loaded by [`llm/model_registry.py`](../llm/model_registry.py). Without `models_file`, the runners preserve one shared legacy backend. With it, config keys route RAG, Episodic, MEM1, hidden states, and judge independently. Registry validation rejects missing model references and unsupported interface names. Supported kinds are base, adapter, and merged; adapter loading requires PEFT and a configured base model. The planned 7B tuned entry is still a placeholder, so the real tuned adapter path has not been exercised.

The contract/profile source files are [`configs/mem1_contract.yaml`](../configs/mem1_contract.yaml), [`configs/mem1_models.yaml`](../configs/mem1_models.yaml), [`agents/mem1/prompts/instruction_base.md`](../agents/mem1/prompts/instruction_base.md), [`agents/mem1/prompts/instruction_tuned.md`](../agents/mem1/prompts/instruction_tuned.md), and [`agents/mem1/prompts/ingest_user.txt`](../agents/mem1/prompts/ingest_user.txt). The contract input order is user, tools JSON, optional context, previous state, then zero or more tool results. The output order is new state, then one response alternative (`tool_call` or `output`). The profile selects a system message; the shared body and parser remain the same.

Contract mode records the full role-message prompt, raw continuation, parsed state/output/tool call, strict and lenient flags, tag counts/order, JSON validity, stray-call flags, retry flag, state token count, truncation/context-length fields, model key and profile in `strategy_specific` artifacts. The registry metadata records the models-file content, referenced file hashes, model keys, interface/profile, and checkpoint fingerprint when available. Run config hashing includes the attached registry metadata. The 1.5B pilot's saved `config.json` provides an example of this metadata.

The SFT training system message and exact training chat-template serialization are not established by the repository. The `tuned` prompt file is therefore not verified to reproduce the actual training serialization. The 1.5B contract pilot used the `base_instructed` profile and cannot establish tuned-model compliance.

### 2.6 Runner, tool replay and artifacts

The shared runner is [`runner/experiment_runner.py`](../runner/experiment_runner.py); artifacts are emitted through [`logging_/artifact_writer.py`](../logging_/artifact_writer.py). A representative real run folder contains:

| Artifact | Contents / purpose |
|---|---|
| `config.json` | Effective configuration, experiment ID, seed, strategy, session metadata, registry metadata if enabled. |
| `status.json` | `RUNNING`, `EVALUATED`, or `FAILED` plus failure location/details. `EVALUATED` means the pipeline completed, not that the answers were good. |
| `conversation.json` | Each turn's prompt/messages, raw continuation, expected answer, score, and strategy-specific diagnostics. |
| `retrieval.json` | Query, retrieved memory items, ranks/scores, source turn IDs and strategy diagnostics. |
| `writes.json` | Memory writes, destination, timing and strategy-specific state/lineage fields. |
| `evaluation.json` | Per-query evaluation results and metric-specific details. |
| `metrics.json` | Aggregate success, answer accuracy, category scores, format rate where available, and timing summary. |
| `timings.json` | Per-turn retrieval/generation/write/total durations and run total. |
| `tool_replay.json` | Replay call log. |
| `memory_state.json`, `memory_dump/` | Strategy state export where enabled. |
| `checkpoints/<turn_id>/turn.json`, `complete.json` | Serialized turn payload and atomic completion marker; hidden state is saved alongside when available. |
| `hidden_states/` | Hidden-state array files and manifest mapping turn IDs to vectors/source roles. |

For example, the contract pilot has [`conversation.json`](../experiments_locomo_mem1_15b_pilot/raw/locomo/locomo_conv-26_s18/mem1/seed1337/conversation.json), [`writes.json`](../experiments_locomo_mem1_15b_pilot/raw/locomo/locomo_conv-26_s18/mem1/seed1337/writes.json), [`evaluation.json`](../experiments_locomo_mem1_15b_pilot/raw/locomo/locomo_conv-26_s18/mem1/seed1337/evaluation.json), and [`timings.json`](../experiments_locomo_mem1_15b_pilot/raw/locomo/locomo_conv-26_s18/mem1/seed1337/timings.json).

The runner supports resume in its shared API. It rejects a saved run if its stored experiment ID does not match the current benchmark/session/strategy/seed/config-hash ID. For an evaluated run it reuses saved metrics if the ID matches. For an interrupted run it restores only the contiguous sequence of checkpoints whose marker and payload exist and whose payload turn ID matches the expected turn; it restores agent state from the last checkpoint. The MAB entry script exposes `--resume` and additionally compares the selected session manifest/config. Other benchmark entry scripts do not all expose that flag. Resume behavior is in [`runner/experiment_runner.py`](../runner/experiment_runner.py) and [`scripts/run_mab.py`](../scripts/run_mab.py).

An important diagnostic detail: the shared `_aggregate()` currently computes MEM1 `format_ok_rate` from write records only. Query format diagnostics are available in `conversation.json`, but are not part of that aggregate field. Therefore a query-inclusive compliance rate must be computed from the per-turn conversation records, not read from `metrics.json` alone.

### 2.7 Evaluators and comparison

The dispatch signature is `evaluate_turn(session, turn, response, llm, params=None)` in [`evaluator/evaluator.py`](../evaluator/evaluator.py). The benchmark scorer signatures and versions are `score_locomo(category_id, response, gold, success_f1=0.5)` / `v2_strict`, `score_adamem(turn, response, llm, judge_model)` / `adamem_hybrid_v1`, `score_mab(turn, response)` / `mab_match_v1`, and `score_ama(response, gold, ama_type=None)` / `ama_proxy_v1`.

LoCoMo's answer extractor prefers `<output>`, then `<answer>`, then falls back to response text after removing an `<IS>` block. Custom AdaMem similarly prefers `<output>`, then `<answer>`, then strips `<IS>`. MAB and AMA reuse the LoCoMo extractor. This preserves legacy answers while allowing contract output tags. See [`evaluator/locomo_metrics.py`](../evaluator/locomo_metrics.py), [`evaluator/adamem_metrics.py`](../evaluator/adamem_metrics.py), [`evaluator/mab_metrics.py`](../evaluator/mab_metrics.py), and [`evaluator/ama_metrics.py`](../evaluator/ama_metrics.py).

### 2.8 Analysis, rescoring and label generators

| Script | Purpose |
|---|---|
| [`scripts/analyze_locomo.py`](../scripts/analyze_locomo.py) | Saved-run LoCoMo coverage, reader-skill, failure taxonomy, category, evidence-age and paired comparison report. |
| [`scripts/rescore_locomo.py`](../scripts/rescore_locomo.py) | Re-evaluates saved LoCoMo responses under the current strict scorer, backs up originals as `_v1` the first time, and can rebuild comparisons, labels and SQLite index. It does not call the model. |
| [`scripts/summarize_locomo.py`](../scripts/summarize_locomo.py) | Summarizes saved LoCoMo artifacts. |
| [`scripts/analyze_adamem.py`](../scripts/analyze_adamem.py) | Model-free per-task AdaMem judge/deterministic/retrieval/staleness analysis. |
| [`scripts/analyze_mab.py`](../scripts/analyze_mab.py), [`scripts/summarize_mab.py`](../scripts/summarize_mab.py) | Saved MAB metrics, aliases, subsets/context lengths, paired comparisons, status and optional label metadata. |
| [`scripts/analyze_ama.py`](../scripts/analyze_ama.py) | Saved AMA proxy, question-type/domain, evidence-proxy, failure and paired summaries; can report constant label columns. |
| [`scripts/judge_ama.py`](../scripts/judge_ama.py) | Optional separate AMA judge workflow; not used in the cited real CPU smoke. |
| [`labeling/read_mlp_labels.py`](../labeling/read_mlp_labels.py) | Query-level and session-level Read MLP labels. |
| [`labeling/write_mlp_labels.py`](../labeling/write_mlp_labels.py) | RAG/Episodic write-lineage labels. |
| [`labeling/importance_labels.py`](../labeling/importance_labels.py) | Hidden-state-linked importance labels for RAG/Episodic source memories. |

### 2.9 Configuration, execution environment and verification

The main real dev/smoke configs are [`configs/phase1_locomo_dev.yaml`](../configs/phase1_locomo_dev.yaml), [`configs/phase1_adamem_dev.yaml`](../configs/phase1_adamem_dev.yaml), [`configs/phase1_mab_dev.yaml`](../configs/phase1_mab_dev.yaml), and [`configs/phase1_ama_cpu_smoke.yaml`](../configs/phase1_ama_cpu_smoke.yaml). The 1.5B LoCoMo configurations are [`configs/phase1_locomo_15b.yaml`](../configs/phase1_locomo_15b.yaml) and the contract-specific [`configs/phase1_locomo_mem1_15b_pilot.yaml`](../configs/phase1_locomo_mem1_15b_pilot.yaml). The contract setup has isolated 7B templates, but those specify CUDA/float16 while the tuned adapter remains a placeholder.

Example entry commands (the commands without `--mock` invoke the configured real model and should not be run without authorization):

```bash
python scripts/run_locomo.py --config configs/phase1_locomo_dev.yaml --mock
python scripts/run_adamem.py --config configs/phase1_adamem_dev.yaml --mock
python scripts/run_mab.py --config configs/phase1_mab_dev.yaml --mock
python scripts/run_ama.py --config configs/phase1_ama_cpu_smoke.yaml --mock
python scripts/analyze_locomo.py experiments_locomo_dev
python scripts/rescore_locomo.py experiments_locomo_dev --datasets datasets_locomo_dev
```

The saved real pilot configs use CPU/float32 and Qwen2.5-0.5B-Instruct or Qwen2.5-1.5B-Instruct. The saved 7B templates target CUDA/float16 but are templates only. The repository records no reproducible CPU model/RAM inventory or GPU model for the cited runs; those hardware details are **[unverified]**. The report's timing values below are sums of saved runner `timings.json` totals across the listed strategy runs, not wall-clock job time. Hidden-state caching means the first strategy in a session can include one-time extraction work that later strategies reuse.

| Saved real run | Model / sample | RAG runner time | Episodic runner time | MEM1 runner time | Evidence |
|---|---|---:|---:|---:|---|
| LoCoMo dev | 0.5B; 3 windows, 21 questions/strategy | 109.6 s | 166.6 s | 446.6 s | [RAG timing example](../experiments_locomo_dev/raw/locomo/locomo_conv-26_s06/rag/seed1337/timings.json); run aggregates across the root's saved timing files. |
| LoCoMo scale pilot | 1.5B; 20 windows, 124 questions/strategy; RAG/Episodic only | 1942.6 s | 2812.3 s | Not run | [RAG timing example](../experiments_locomo_15b/raw/locomo/locomo_conv-41_s17/rag/seed1337/timings.json); [manifest](../experiments_locomo_15b/locomo_window_manifest.json). |
| LoCoMo contract pilot | 1.5B; 1 window, 13 questions/strategy | 176.3 s | 191.0 s | 521.3 s | [MEM1 timing](../experiments_locomo_mem1_15b_pilot/raw/locomo/locomo_conv-26_s18/mem1/seed1337/timings.json); [manifest](../experiments_locomo_mem1_15b_pilot/locomo_window_manifest.json). |
| Custom AdaMem dev | 0.5B; 25 independent task sessions/strategy | 279.0 s | 1221.8 s | 2427.9 s | [RAG timing example](../experiments_adamem_dev/raw/adamem/S001__T01/rag/seed1337/timings.json); [manifest](../experiments_adamem_dev/adamem_task_manifest.json). |
| MAB dev | 0.5B; 4 contexts, 40 questions/strategy | 9047.8 s | 6343.0 s | 1302.9 s | [RAG timing example](../experiments_mab_dev/raw/memoryagentbench/mab_fc_sh_6k_r4/rag/seed1337/timings.json); [manifest](../experiments_mab_dev/mab_context_manifest.json). |
| AMA CPU smoke | 0.5B; 1 episode, 12 questions/strategy | 73.4 s | 110.5 s | 53.0 s | [MEM1 timing](../experiments_ama_cpu_smoke/raw/ama_bench/ama_text2sql_128/mem1/seed1337/timings.json); [manifest](../experiments_ama_cpu_smoke/ama_episode_manifest.json). |

**Saved real pilot results.** The following values come from saved analyses or run metrics, not config targets:

| Run | RAG | Episodic | MEM1 | Interpretation and evidence |
|---|---|---|---|---|
| LoCoMo 0.5B, 3 windows, 21 questions/strategy | Strict success 0/21; mean F1 0.17 | 1/21; mean F1 0.21 | 0/21; mean F1 0.00; abstention 21/21 | Only 3 windows; per-question intervals are optimistic because questions are clustered. [Analysis](../experiments_locomo_dev/analysis_locomo.txt). |
| LoCoMo 1.5B, 20 windows, 124 questions/strategy | Strict success 0.39; mean F1 0.40; evidence availability 0.81 | 0.19; mean F1 0.20; evidence availability 0.44 | Not run | Paired question outcomes: both 16, RAG only 32, Episodic only 8, neither 68; sign-test p reported as 0.000 by the analysis formatter. [Analysis](../experiments_locomo_15b/analysis_locomo.txt). |
| LoCoMo MEM1 contract pilot, 1.5B, 13 questions | 0/13 success; mean F1 0.125 | 0/13; mean F1 0.108 | 0/13; mean F1 0.0081; 0/13 query format-compliant | Among 24 ingest writes, 1 was strict-format-compliant. The `metrics.json` `format_ok_rate` is write-only; counting all 37 conversation records gives 1/37 strict compliant. [MEM1 metrics](../experiments_locomo_mem1_15b_pilot/raw/locomo/locomo_conv-26_s18/mem1/seed1337/metrics.json), [conversation](../experiments_locomo_mem1_15b_pilot/raw/locomo/locomo_conv-26_s18/mem1/seed1337/conversation.json). |
| Custom AdaMem pilot, 0.5B, 25 tasks/strategy | Judge success 19/25 (0.76); mean judge score 0.864 | 22/25 (0.88); mean judge score 0.89 | 13/25 (0.52); mean judge score 0.732 | Deterministic normalized accuracy was 0 for each strategy. The same 0.5B backbone judged its own generated answers. [Saved analysis](../experiments_adamem_dev/analysis_adamem.txt). |
| MAB dev, 0.5B, 40 questions/strategy | 11/40 (0.275) | 10/40 (0.25) | 3/40 (0.075); abstained 19/40 | Normalized alias substring success, not strict exact match. Aggregate is computed from the four saved context run metrics per strategy; see [manifest](../experiments_mab_dev/mab_context_manifest.json) and representative [RAG metrics](../experiments_mab_dev/raw/memoryagentbench/mab_fc_sh_6k_r4/rag/seed1337/metrics.json). |
| AMA CPU smoke, 0.5B, 12 questions/strategy | Proxy success 0/12; mean token F1 0.173 | 0/12; 0.163 | 0/12; 0.020; abstained 12/12; ingest format rate 0 | This is one TEXT2SQL episode and uses `ama_proxy_v1`, not the official judge. [Saved analysis](../experiments_ama_cpu_smoke/analysis_ama.txt), [MEM1 metrics](../experiments_ama_cpu_smoke/raw/ama_bench/ama_text2sql_128/mem1/seed1337/metrics.json). |

The 7B MEM1 mock integration roots contain 9 LoCoMo, 75 AdaMem, 12 MAB, and 60 AMA `EVALUATED` strategy runs, all tagged `contract_v1_1`. Standard MockBackend conversations had 82, 719, 62, and 678 strict-format failures respectively; these are mock plumbing artifacts and do not indicate real 7B behavior. The separate scripted pre-flight's `MOCK_PLUMBING_PASS` checks only establish the harness structure. See [`docs/mem1_preflight.md`](mem1_preflight.md) and each `experiments_*_mem1_7b_mock/` raw run tree.

The current full pytest run completed with **65 passed**, **13 warnings**, and 13 subtests passed under Python 3.14.6 in the current Linux workspace. The warnings were dependency deprecations, including an unset `pytest-asyncio` fixture-loop scope. The historical experiment configs do not record Python interpreter versions, so this test runtime should not be attributed to every saved pilot. Test coverage is organized as follows:

| Test module | Coverage |
|---|---|
| [`tests/test_locomo.py`](../tests/test_locomo.py), [`tests/test_scoring_v2.py`](../tests/test_scoring_v2.py) | Evidence parsing, window construction/sampling, strict scoring, rescoring/analysis behavior. |
| [`tests/test_adamem.py`](../tests/test_adamem.py) | Task-prefix expansion, source data/artifacts, deterministic normalization, judge parsing/dispatch, answer extraction and hidden-state caching. |
| [`tests/test_mab.py`](../tests/test_mab.py), [`tests/test_mab_metrics.py`](../tests/test_mab_metrics.py) | Chunking, aliases, sampling/manifests, success and abstention rules, stale-answer diagnostic and no-judge dispatch. |
| [`tests/test_ama.py`](../tests/test_ama.py) | Episode serialization/filtering/sampling, proxy numeric handling, abstention, no-judge default, optional judge parser and query instruction. |
| [`tests/test_runner_roles.py`](../tests/test_runner_roles.py) | Turn-role behavior, tool replay, query immutability, validation, comparison ties/failures, Episodic score components and label generation. |
| [`tests/test_mem1_contract.py`](../tests/test_mem1_contract.py) | YAML validation, fixtures, parser strict/lenient rules, profile body equality, tag renaming, benchmark slots, no tool execution/retry and state preservation. |
| [`tests/test_model_registry.py`](../tests/test_model_registry.py) | Role routing, MEM1-only model switching, hashes, legacy shared backend and placeholder refusal. |
| [`tests/test_prompt_hooks.py`](../tests/test_prompt_hooks.py) | Golden legacy prompt stability and optional benchmark query instruction insertion. |

### Current implementation limits

1. No tuned MEM1 adapter/merged weights are configured and no real 7B run exists.
2. The untuned 1.5B contract pilot had very low strict compliance: its query outputs generally used JSON/tool-like text rather than `<IS>` followed by `<output>`; its memory state degraded and its saved benchmark success was zero.
3. The aggregate MEM1 `format_ok_rate` is write-only, so query compliance must be aggregated from `conversation.json` separately.
4. The 1.5B contract pilot's `prompt_tokens` diagnostic is recorded as 2 in inspected turns despite full system/user messages; prompt-token accounting should be treated as suspect until corrected and revalidated.
5. Episodic retrieval uses per-query min-max scaling and constant importance, so its score has not been validated as a stable learned relevance ranking.
6. Custom AdaMem's same-backbone judge can bias scores; its deterministic exact-normalized diagnostic produced different results in the saved pilot.
7. MAB and AMA do not provide gold evidence-turn labels needed for ground-truth retrieval coverage; AMA's cited score is a lexical proxy.
8. The 1.5B LoCoMo 20-window sample has no multi-hop questions; the smaller LoCoMo samples are correlated by conversation/window.
9. Group-based dataset splitting is implemented, but small pilot group counts can produce train-only outputs and do not establish robust generalization. Several label features remain zero or null placeholders; `WRONG_STORE` is unavailable with independent stores.
10. Hardware inventory, SFT system prompt/chat-template provenance, and tuned checkpoint identity/hash remain **[unverified]** in the repository.

## Source-of-truth note

No `docs/report_draft.md` was present during this write-up. The report therefore reflects current source, configs, tests, and saved artifacts rather than making unverified draft edits. The companion [`PHASE1_REPORT_VERIFICATION.md`](PHASE1_REPORT_VERIFICATION.md) records the source checks and unresolved items.