# AdaMem Phase 1: Project Context and Implementation Handoff

This document summarizes the current repository so a new AI assistant can continue work without relying on earlier chat history. It describes implemented benchmark adapters, the three memory agents, the experiment lifecycle, saved pilot results, and known limitations. Treat the checked-in code and frozen run artifacts as the source of truth; distinguish mock plumbing runs from real-model runs.

## 1. Project purpose and scope

AdaMem Phase 1 is an evaluation harness for comparing three independent memory strategies on conversation/task benchmarks:

1. **RAG**: store each observed turn and retrieve semantically similar turns.
2. **Episodic**: store individual experiences, periodically create reflections, and retrieve by a weighted combination of recency, relevance, and importance.
3. **MEM1**: keep one compact, continually rewritten `<IS>` state.

The project also emits model-free training/analysis datasets for read selection, write decisions, and memory importance. Those labels are derived from saved runs and do not require additional model calls. The purpose is Phase 1 research infrastructure and pilot analysis, not a production memory service or a benchmark-wide statistical conclusion.

The repository originally began with a synthetic mock scaffold. It now has adapters for LoCoMo, the custom AdaMem session benchmark, MemoryAgentBench (MAB), and AMA-Bench. Each benchmark has its own loader, evaluator/scoring dispatch, runner entrypoint or config, analysis script, and isolated output roots.

## 2. Repository map

- `agents/`: common agent API and RAG, Episodic, MEM1 implementations.
- `benchmarks/`: input adapters that map source benchmark records to canonical `TaskSession` / `Turn` objects.
- `schema/task_session.py`: shared turn/session contract.
- `runner/experiment_runner.py`: shared per-session/per-seed/per-strategy execution, checkpoint/resume, hidden-state extraction, logging, and evaluation loop.
- `llm/qwen_wrapper.py`: real Transformers Qwen backend and mock backend; generation and hidden-state extraction.
- `tools/replay.py`: deterministic replay of recorded tool calls/results (does not invoke real benchmark tools).
- `evaluator/`: generic dispatch and benchmark-specific metrics for LoCoMo, AdaMem, MAB, and AMA.
- `logging_/`: raw artifact writer and run checkpoints.
- `comparison/`: strategy comparison/winner logic.
- `labeling/`: importance, read-MLP, and write-MLP dataset generation.
- `db/index.py`: SQLite index over experiment artifacts; output files remain the authoritative run artifacts.
- `scripts/run_*.py`: benchmark entrypoints; `scripts/analyze_*.py` and `scripts/summarize_*.py` post-process saved results.
- `configs/`: frozen development/pilot configurations.
- `docs/`: benchmark inspection and phase reports; this file is the consolidated handoff.

## 3. Shared data and execution model

### Canonical data

The benchmark loaders produce `TaskSession` values containing ordered `Turn` records. A turn has a role, observation, metadata, optional expected answer/category/task ID, tool-call information, and flags that control whether it is scored or whether the agent writes after it. The runner operates on these roles rather than having benchmark-specific control flow:

- **`ingest`**: call `agent.observe(turn)`. No answer is generated except strategy-specific maintenance such as MEM1 state rewriting or Episodic reflection. Ingest turns are not scored.
- **`query`**: retrieve context, generate an answer, score if marked scorable. Query turns do not write back, so all questions in a session see the memory state built from its ingest turns.
- **`turn`**: legacy retrieve/generate/write lifecycle; used where the adapter supplies interactive turns or replayable tools.

For non-ingest turns, available recorded tool calls are replayed from the fixture before generation. The runner records the prompt/response, retrieval, writes, state snapshot, timing, hidden state, and evaluation. It writes a checkpoint after each completed turn, making interrupted strategy runs resumable from their last contiguous complete checkpoint. Completed matching runs are reused by resume mode; a config/experiment-ID mismatch is rejected.

The Qwen wrapper also extracts hidden-state vectors for ingest observations and generated responses. These feed the importance-label data. Ingest hidden states are cached per session and shared between strategy runs when the runner can reuse them; this matters when interpreting per-strategy timings.

### Shared agent interface

`agents/base.py` defines `retrieve`, `generate`, `write`, `observe`, `reset`, and `get_state_snapshot`, plus serializable `RetrievalRecord`, `WriteRecord`, and `GenerationRecord` records. `observe` is the ingest/write path. `write` is the post-answer write path. A query uses retrieval plus generation and does not update state. This separation is important: the custom benchmark and MAB use task-first sessions with ingest followed by one or more questions, while LoCoMo and AMA adapters map their own data to the same contract.

## 4. Agent implementation

### RAG (`agents/rag/agent.py`)

- Stores every ingest observation as a separate memory; on a write-enabled interactive turn, stores observation plus generated response.
- Embeds each memory and query with `BAAI/bge-small-en-v1.5` in real runs. Uses normalized vectors and cosine/dot-product top-k retrieval, with FAISS when available and a NumPy fallback.
- In mock mode, a deterministic hash embedder replaces BGE; it is strictly for plumbing and has no semantic retrieval quality.
- Each returned memory includes its ID, source turn, rank, similarity, and content for artifact and evidence analysis.
- It does not consolidate or remove memories. One full observation is embedded per memory; SentenceTransformer has a 512-token maximum sequence length in the current setup, so long text can be truncated for embedding even though the full text is stored.

### Episodic (`agents/episodic/agent.py`)

- Stores each observation as an episode in an in-memory SQLite table with its embedding, source turn, and importance value.
- Current Phase 1 importance is a **constant placeholder value of 5**, not a learned scorer.
- Every configured interval (normally five stored turns), it asks the LLM to summarize recent episodes into a reflection and stores that reflection as another retrievable episode.
- Retrieval scores all stored episodes using min-max normalized recency, relevance, and importance with configured weights, then returns top-k.
- Reflection prompt size is not explicitly truncated. Very long observations or assembled reflection prompts can exceed the model context window.
- **Known implementation issue:** per-query min-max normalization across all candidates can suppress or distort retrieval score differences; documented analyses treat Episodic comparisons as confounded until this is audited/fixed.

### MEM1 (`agents/mem1/agent.py`)

- Maintains one string state (`<IS>`) and sends the current state plus each new observation to the model to rewrite it under a configured word cap (typically 512 words).
- It requires the generated response to contain a nonempty `<IS>...</IS>` block. If parsing fails or the block is empty, it retains its previous state and records `format_ok=False`; it does not store refusal text as memory.
- Queries use the saved state as context. Query responses must be wrapped in `<answer>...</answer>` for extraction; query does not rewrite the state.
- This is a base Qwen model prompted to imitate MEM1-style behavior, not an SFT MEM1 adapter/checkpoint. Config currently names `checkpoint: base`.
- MEM1 has shown unstable compliance on small-model CPU pilots; empty state after parse failures makes subsequent abstention inevitable. Do not interpret those runs as clean tests of state capacity.

**MEM1 contract/tuned setup (added after the pilots above).** Optional registry mode (`models_file` → `mem1.interface: contract_v1_1`) adds the shared v1.1 contract, system-message profiles, benchmark-specific observation mapping, `<output>` parsing, strict/lenient format diagnostics, and explicit no-execution handling for generated tool calls. Legacy prompt mode remains the default when no model registry is configured. The selected design routes RAG/Episodic through base `Qwen/Qwen2.5-7B` and MEM1 through a tuned adapter, with the adapter path still a placeholder; no tuned-weight or real-model gate run is complete. See [`docs/mem1_tuned_setup.md`](mem1_tuned_setup.md), [`docs/mem1_preflight.md`](mem1_preflight.md), and `docs/mem1_preflight.json` for policy, commands, and mock-only gate results.

Four isolated 7B configuration templates reference `configs/mem1_models.yaml`: `phase1_locomo_mem1_7b.yaml`, `phase1_adamem_mem1_7b.yaml`, `phase1_mab_mem1_7b.yaml`, and `phase1_ama_mem1_7b.yaml`. Their mock integration runs are separate from the historical pilot roots. The scripted MEM1 pre-flight passed its mock plumbing checks for all four loaders; this is not evidence of model compliance.

## 5. Benchmark implementations and development results

All metrics below are from small pilot/dev subsets, generally one seed and Qwen2.5-0.5B-Instruct on CPU. They are directional diagnostics, not leaderboard claims. Be careful to label an output as mock when using `_mock` artifacts.

### 5.1 LoCoMo

**Implementation.** `benchmarks/locomo.py` loads LoCoMo conversations, selects windows/questions, and maps them into task sessions. Categories 1–4 are included in the dev config; adversarial category 5 is excluded for Phase 1. The runner uses tool-free memory QA. `evaluator/locomo_metrics.py` reports token-F1, strict/lenient success and other retrieval/answer diagnostics. `scripts/run_locomo.py`, `scripts/analyze_locomo.py`, `scripts/summarize_locomo.py`, and `scripts/rescore_locomo.py` handle execution and post-run analysis. Config: `configs/phase1_locomo_dev.yaml`.

**Saved real-model pilot.** `experiments_locomo_dev/` contains three windows from `conv-26`, 21 questions per strategy (63 answers total), with 0.5B CPU inference. Strict success: RAG 0/21, Episodic 1/21, MEM1 0/21. Mean strict F1 was approximately RAG 0.17, Episodic 0.21, MEM1 0.00. RAG had about 0.90 evidence coverage but answered incorrectly on many evidence-present questions, suggesting a reader/generation weakness. Episodic coverage was about 0.33, consistent with retrieval misses. MEM1 abstained on all questions; its initial memory writes were often empty or malformed (format compliance was 9/16, 8/21, and 8/24 by window).

**Interpretation limits.** Only three windows from one conversation; questions within windows are correlated. Low 0.5B performance and MEM1 format problems dominate. Score confidence intervals are per-question and optimistic. `experiments_locomo_dev/analysis_locomo.txt` is the main saved interpretation. `experiments_locomo_15b/` also exists, but inspect its manifest/results before describing it as a completed or comparable run.

### 5.2 Custom AdaMem session benchmark

**Implementation.** `benchmarks/adamem.py` reads the provided AdaMem sessions, memory graph, artifacts, and tasks. Main benchmark source has 50 sessions and 646 tasks; each task becomes an independent episode with a fresh agent state, ingesting the conversation through the task's `evaluation_turn` before asking the task question. The five `pilot_sessions` are separate legacy/smaller data and are not part of the main aggregate by default. Tool outputs and referenced artifacts are static text; no live API/tools are called. Main data/format guidance lives in `benchmarks/adamem/README.md` and the implementation handoff file.

`evaluator/adamem_metrics.py` uses a same-backbone Qwen judge for primary task success, with deterministic normalized answer matching as a diagnostic. It also maps retrieved source turns to graph memory IDs for RAG/Episodic and estimates MEM1 graph coverage through state-content token recall at a configured threshold. `scripts/run_adamem.py` and `scripts/analyze_adamem.py` provide the entrypoints.

**Saved real-model pilot.** `experiments_adamem_dev/` uses the `pilot` subset: 5 sessions × 5 tasks = 25 tasks, run with RAG/Episodic/MEM1 (75 strategy-task evaluations), Qwen2.5-0.5B CPU. The same-backbone judge reported success: Episodic 22/25 (0.88), RAG 19/25 (0.76), MEM1 13/25 (0.52). Mean judge score: approximately 0.89, 0.864, and 0.732 respectively. Deterministic exact/normalized accuracy was 0 across strategies, demonstrating the difference between the tolerant LLM judge and deterministic check. Episodic retrieval precision/recall was 0.147/0.85; RAG 0.353/0.65; MEM1 graph mapping proxy reported 0/0. Staleness rates were ~0.195 Episodic, 0.383 RAG, and 0.20 MEM1.

**Interpretation limits.** Only 25 tasks from five source sessions, with one Qwen seed and the agent model judging its own answers. This creates judge bias and parsing/consistency risk (each of Episodic and MEM1 had one judge parse failure). The 646-task main set has not been run as a full real-model evaluation. MEM1's graph-recall figures are a content proxy, not directly comparable to external retrieval metrics. Detailed results: `experiments_adamem_dev/analysis_adamem.txt/json`.

### 5.3 MemoryAgentBench (MAB)

**Implementation.** `benchmarks/memoryagentbench.py` loads the local FactConsolidation Parquet split, creates task episodes, and keeps the upstream's 4096-token chunk size for context ingestion. The implemented Phase 1 subset is Conflict_Resolution / FactConsolidation, selecting single-hop and multi-hop contexts at nominal 6K and 32K, with 10 questions per context in the dev config. Source inspection/data provenance is documented in `docs/mab_inspection.md`; run and score details are in `docs/mab_analysis.md` and `docs/mab_resume.md`. `evaluator/mab_metrics.py`, `scripts/run_mab.py`, `scripts/analyze_mab.py`, and `scripts/summarize_mab.py` provide scoring and analysis. Primary match is upstream-style normalized substring matching; strict exact match is diagnostic.

**Saved real-model dev run.** `experiments_mab_dev/raw/` has 12/12 `EVALUATED` runs: 4 contexts × 3 strategies, 10 questions/context = 40 evaluated questions per strategy. Weighted success/answer-accuracy was RAG 0.275 (11/40), Episodic 0.25 (10/40), MEM1 0.075 (3/40). MEM1 abstained on 19/40 (0.475); RAG did not abstain; Episodic abstained on 1/40. At 6K single-hop, RAG 4/10 and Episodic 3/10; at 32K single-hop each 6/10; at 6K multi-hop each RAG/Episodic 1/10; at 32K multi-hop all strategies 0/10. MEM1 succeeded 1/10 on 6K single-hop and 2/10 at 32K single-hop, zero on multi-hop. Its low result is accompanied by high abstention, particularly in 6K multi-hop (9/10), so state-writing/format handling is a concern.

32K CPU runs were expensive: per strategy-context totals ranged from roughly 2,300 to 3,850 seconds, compared with about 120–700 seconds for most 6K runs. These are measured run totals, not clean scaling benchmarks. No aggregate `analysis_mab.txt` is present in the real output root; summaries above were computed from the per-run `metrics.json` and `status.json` artifacts. The MAB pilot includes only one context per subset/length cell and ten questions per context; question-level statistics are clustered by context. No gold evidence positions/structured stale-answer annotations are available for the selected rows, so evidence-conditioned reader skill and stale-answer accuracy cannot be established.

The local dataset snapshot inspection found four total dataset splits (146 rows); this pilot uses only Conflict_Resolution. Nominal upstream context length and locally measured Qwen tokenizer length are not identical. The 4096-token chunk size refers to ingestion chunking and should not be confused with the nominal row context label or full generation prompt length.

### 5.4 AMA-Bench

**Implementation.** `benchmarks/ama_bench.py` loads the AMA tool-use trajectories and forms episodes from their recorded trajectory and questions. The Phase 1 configuration selects TEXT2SQL and WEB, applies a 32,768-token serialized-episode selection cap, uses types A–D, and has an AMA-specific query instruction to request concise but complete answers. Tool traces are replayed from their fixed data; no autonomous real tool calls are performed. `evaluator/ama_metrics.py` defines deterministic `ama_proxy_v1`; an optional separate judge hook exists in `evaluator/ama_judge.py` and `scripts/judge_ama.py`, disabled by default. `scripts/analyze_ama.py` produces per-question and aggregate proxy reports. Phase-by-phase implementation/audit notes are in `docs/ama_phase1.md` through `docs/ama_phase6_cpu_smoke.md`.

The normal dev config selects up to 20 episodes (10 per domain), all four question types, and is intended for pipeline/pilot runs. `experiments_ama_dev_mock/` contains the 20-episode mock plumbing run: 60/60 strategy runs evaluated, but all mock answer scores are non-performance diagnostics. Its 240 questions/strategy all tied on success; no read-MLP training examples were produced from those ties.

**Saved real-model smoke.** `experiments_ama_cpu_smoke/` contains one shortest eligible TEXT2SQL episode (`ama_text2sql_128`), 11 ingest turns and 12 questions; Qwen2.5-0.5B CPU float32. All three runs evaluated. Deterministic proxy success was 0/12 for every strategy; mean token F1 was RAG 0.173, Episodic 0.163, MEM1 0.020; abstention 2/12, 1/12, and 12/12. The proxy's paired comparison was entirely tied on task success. Most importantly, MEM1 had `format_ok_rate=0`, all 11 persisted states empty, and answers did not contain the expected `<IS>...</IS>` blocks. This run therefore did not test how well a populated bounded state performs. Also, 8/9 tool calls at steps 2–9 returned the same HTTP 500, so the single episode is an error-heavy trace. Scores are proxy diagnostics, not the official AMA LLM-judge metric; no judge run was made. See `docs/ama_phase6_cpu_smoke.md` and `experiments_ama_cpu_smoke/analysis_ama.txt`.

## 6. Run commands and output handling

Use the repository environment with required model/data dependencies installed. Mock runs are safe for validating plumbing and use separate `_mock` outputs. Real runs can consume substantial RAM/time and should use a new frozen config/output root. Runners generally refuse to overwrite existing outputs; MAB supports resume/checkpoint behavior for interrupted work.

```bash
# Custom AdaMem pilot, real config; --mock is available for plumbing
python scripts/run_adamem.py --config configs/phase1_adamem_dev.yaml
python scripts/analyze_adamem.py experiments_adamem_dev

# LoCoMo development subset
python scripts/run_locomo.py --config configs/phase1_locomo_dev.yaml
python scripts/analyze_locomo.py experiments_locomo_dev

# MemoryAgentBench FactConsolidation dev subset (CPU 32K contexts can take a long time)
python scripts/run_mab.py --config configs/phase1_mab_dev.yaml
python scripts/analyze_mab.py experiments_mab_dev

# AMA mock development run or the already-approved one-episode CPU smoke config
python scripts/run_ama.py --mock
python scripts/run_ama.py --config configs/phase1_ama_cpu_smoke.yaml
python scripts/analyze_ama.py experiments_ama_cpu_smoke --datasets datasets_ama_cpu_smoke
```

The command list is illustrative, not an instruction to rerun models. Existing artifacts should be read before launching expensive work. Keep mock and real result roots clearly labeled.

## 7. Work completed

- Established shared session/turn schema, three-agent interface, Qwen and mock backends, tool replay, task-first runner, per-turn checkpointing/resume, artifact logging, SQLite indexing, strategy comparison, and model-free label generation.
- Integrated LoCoMo end-to-end, including question/window selection, F1/scoring, rescoring/analysis, and a real 0.5B CPU three-window pilot.
- Integrated the custom AdaMem benchmark loader/evaluation/analysis. Ran 25 pilot tasks × three strategies against 0.5B CPU; the 646-task main manifest/config exists but the full main set has not been evaluated.
- Integrated MAB with local data provenance, upstream 4096-token chunks, FactConsolidation subset selection, normalized match scoring, analysis/summarization, and checkpoint/resume. A 4-context, 40-question-per-strategy real 0.5B CPU dev run is complete.
- Integrated AMA-Bench with A–D query types, a 32,768-token episode-selection cap, deterministic proxy evaluator, disabled optional judge hook, mock run, and one real 0.5B CPU smoke run.
- Added the opt-in MEM1 v1.1 contract/model registry path, mock pre-flight gate/report, and isolated 7B per-benchmark config templates. Tuned weights are still unavailable; only mock pre-flight results exist.
- Added isolated configs, artifact roots, analysis reports, and regression tests. Do not assume every test suite was rerun after every later change; consult git history/current state if test status matters.

## 8. Current state and limitations to keep in view

1. **The work is still pilot-scale.** No benchmark-wide multi-seed study exists. LoCoMo uses three windows from one conversation; custom AdaMem uses 25/646 tasks; MAB uses four contexts and 40 questions per strategy; AMA real run uses one episode and 12 questions.
2. **Small model + CPU constraints affect quality and runtime.** Saved real pilots use Qwen2.5-0.5B-Instruct on CPU, not the 7B target suggested in early scaffold notes. Long 32K MAB runs take tens of minutes per strategy/context. Do not infer deployment throughput from them.
3. **MEM1 is a major unresolved quality issue.** The base model often fails `<IS>` format, leaving memory empty; in AMA it was empty after every ingest turn. Runs with empty state measure prompt compliance failure, not the intended compressed-memory strategy. SFT checkpoint is not integrated/used in current configs.
4. **Episodic retrieval scoring needs audit.** Min-max normalization over all stored candidates is known to confound results; importance is a constant placeholder, not a trained importance model.
5. **Evaluation methods differ by benchmark.** LoCoMo uses token-F1/strict success; custom AdaMem uses a same-backbone judge plus deterministic diagnostics; MAB uses normalized substring matching; AMA's saved real result uses lexical/numeric proxy scoring. Cross-benchmark success rates are not directly comparable.
6. **Judge bias and parse failures.** Custom AdaMem's Qwen judge is the same model as the answer generator, so scores can be generous/self-consistent and can fail to parse. Official AMA judge is optional and was not run.
7. **Retrieval/evidence diagnostics are imperfect.** MEM1 has no explicit source IDs; state-to-node mapping is a token-overlap proxy. AMA has no gold evidence turn IDs and uses gold-token recall threshold. MAB selected data lacks evidence-position annotations. These should not be described as ground-truth retrieval recall.
8. **Dataset coverage is deliberately narrow in pilots.** MAB uses only FactConsolidation Conflict_Resolution. AMA smoke selected only one TEXT2SQL session. LoCoMo pilot uses one conversation. The custom benchmark's full main set remains unrun.
9. **Long-input/context behavior.** BGE embedding input truncates at its 512-token sequence length; Episodic reflection joins full observations; MEM1 prompt length and generator prompt length can exceed Qwen context. Token caps on source episodes do not fully reserve prompt and generation overhead.
10. **Labels are not production-ready training data.** Some features are placeholders/constant, evidence labels may be unavailable, ties can leave read-MLP train sets empty, and wrong-store labels cannot be inferred while each strategy has an isolated store. Group/session-level split and leakage checks must be honored before training.
11. **Network/cache dependence.** Real runs need cached/downloadable Hugging Face models and benchmark data. Optional Hub metadata requests have failed under DNS restrictions even when cached weights allowed execution.
12. **Inspect existing results before rerunning.** Raw run artifacts and manifests may be large. The top-level `analysis_*.txt/json`, manifests, `status.json`, `metrics.json`, and this handoff are efficient starting points. MAB's current completed real pilot has per-run metrics but no generated aggregate analysis file under its experiment root.

## 9. Best files to read first in a new AI chat

1. `docs/ADAMEM_PHASE1_PROJECT_HANDOFF.md` (this document).
2. `README.md` and `schema/task_session.py` for the original architecture/schema.
3. `agents/base.py`, then each `agents/*/agent.py` for actual strategy behavior.
4. Relevant benchmark adapter, config, run script, and evaluator.
5. Saved result: `experiments_<benchmark>*/analysis_*.txt` where present; for MAB inspect `experiments_mab_dev/raw/**/metrics.json` and `status.json`.
6. AMA implementation progression: `docs/ama_phase1.md` through `docs/ama_phase6_cpu_smoke.md`; MAB inspection/analysis: `docs/mab_inspection.md`, `docs/mab_analysis.md`, `docs/mab_resume.md`.

When continuing work, preserve benchmark-specific output roots and do not overwrite saved pilot artifacts. Clearly state whether a run is mock or real, the model/device, exact dataset subset, scoring method, and sample size.
