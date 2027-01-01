# Task: implement the adaptive memory agent (AdaMem) using the three trained MLPs

Repo to change: `~/Downloads/Major/adamem_phase1`. MLP repo (read only): `~/Downloads/Major/adamem_MLP`.

## Where things are
Both folders are in this workspace, under `/home/hang_kulung21/Downloads/Major/`.
- `adamem_phase1/`: agents, runner, loaders, judge code. **All new code and outputs go here.**
- `adamem_MLP/` (**read only**): `read_mlp/`, `write_mlp/`, `importance/` (feature and model code), `models/`, `datasets/` (including `datasets/read_mlp/splits.json`), `full_benchmark_runs(1)/` (Phase 1 runs, including MEM1 states) and `judge/` (Phase 1 judge results).

Start Stage 0 by confirming you can read both folders. If you cannot, stop and tell me.

## Rules
- Do not change the RAG, Episodic v2 or MEM1 agents, the benchmark loaders, the evaluators or any Phase 1 output. Additions only.
- **No real-model run and no judge call without my approval.**
- No retraining and no threshold or keyword changes. The MLPs are frozen.
- Work in stages and stop after each. If the code differs from this plan, stop and ask.
- Scope: **AdaMem and LoCoMo only.** The MLPs were not trained on MAB or AMA.

## Design

### Ingest turn (`observe`)
1. Update the MEM1 `<IS>` state. This happens on every turn.
2. Strip the turn header exactly as in training (AdaMem `[turn N | role]`, LoCoMo `[date] Speaker:`), embed with BGE and run the Importance Scorer (5-seed average).
3. Route:
   - score < 0.1971: no external write
   - 0.1971 <= score < 0.3684: Write-Back Router (16 features, 5-seed MLP). p_epi > 0.5 writes Episodic, else RAG
   - score >= 0.3684: write both
4. Keep the full turn history for features, including turns that were not stored.
5. Log turn_id, score, class, p_epi and destination.

### Query turn
1. Before choosing, compute the 20 Read features: search RAG and Episodic and read `<IS>`. As in training, the features ignore the evaluation turn itself.
2. Read MLP gives (w_rag, w_epi, w_mem1).
3. Answer by mixing: base Qwen2.5-7B, RAG prompt format. `<IS>` is always included. RAG and Episodic each get w x 800 tokens of retrieved lines (w from step 2; whole lines, best first, up to top 5; the same turn only once). w_mem1's share of the 800 is unused. There is no pick-one mode, and the MEM1 adapter does not answer.
4. An empty or gated store returns nothing; define each dependent feature as the training code does for missing values, and log every such case. If the training code has no rule, stop and ask.

### Configurations
| name | write | read |
|---|---|---|
| full | scorer + router | mix, Read MLP weights |
| no_scorer | write every turn to both | mix, Read MLP weights |
| no_router | scorer; partial goes to RAG | mix, Read MLP weights |
| no_selector | scorer + router | mix, fixed weights of 1/3 each |

Baselines are the existing Phase 1 RAG, Episodic and MEM1 answers, filtered to the same questions. Do not rerun them.

### MEM1 state
The state update does not depend on gating, so first try to replay the per-turn states saved in the Phase 1 MEM1 runs (no ingest LLM calls). Check that every turn has a saved state, including turns where the update was rejected. If not complete, report and ask.

## Stage 0: read and report (no edits)
Read `agents/base.py`, the three agents, `runner/`, the two loaders, `llm_judge/`, and in `adamem_MLP`: `read_mlp/features.py`, `write_mlp/features.py`, `importance/build.py`, the frozen proposals and `models/`. Report: how a new strategy is registered; how saved MEM1 states can be read; what each feature function needs as input; every place where live values could differ from training. Propose the file list.

## Stage 1: port the MLPs (no LLM)
- `agents/adaptive/` with `importance.py`, `write_router.py`, `read_selector.py`, `features_*.py`. Copy models, scalers, feature order and thresholds to `models/adaptive/` with SHA-256 hashes.
- Feature code must be shared with, or copied unchanged from, the training code.
- **Parity tests on dev rows only:** rebuilt Read features match `read_mlp_dataset.csv`; Write features match `write_mlp_dataset.csv`; importance scores from live text equal scores from the stored embeddings. Tolerance 1e-5. Model outputs match those of the MLP repo's own loading code.
**Stop.**

## Stage 2: the agent (mock LLM, real BGE)
- `AdaptiveAgent` implementing reset, retrieve, generate, observe, write and get_state_snapshot, reusing the existing RAG and Episodic v2 classes as its two stores. Episodic's own LLM importance rating and reflections stay unchanged.
- New configs `phase1_{adamem,locomo}_adaptive.yaml`. Outputs go to new folders with the usual artifacts plus `routing.json` (all scores, features, weights, destinations, token counts, MLP time).
- Tests: the three write classes; fresh stores per session; resume from checkpoint gives the same decisions; a query writes nothing.
**Stop.**

## Stage 3: offline check of gating (dev sessions, BGE only, no LLM)
Apply the scorer and router to dev sessions. Report per benchmark: turns skipped / to RAG / to Episodic / to both; evidence turns stored; and RAG top-5 evidence recall with gated and with full stores. Mark it as optimistic, since the MLPs were trained on these sessions.
**Stop.**

## Stage 4: real-model pilot (needs approval)
Two dev sessions per benchmark, all four configurations. First check, with gating off: RAG and Episodic retrievals match the Phase 1 retrievals, and the Read weights equal the model's output on the dataset features for the same questions. Report every mismatch, any line dropped by the token budget, and the estimated LLM calls and hours for Stage 5.
**Stop.**

## Stage 5: held-out run (needs approval)
- Only the held-out groups in `datasets/read_mlp/splits.json`: 10 AdaMem sessions (127 questions) and 2 LoCoMo conversations (214 questions).
- Freeze configs, code and model hashes first. Same seed and generation settings as Phase 1. Run each configuration once; a crashed session may resume, without changing code.
**Stop.**

## Stage 6: judge and report (needs approval)
- Judge with the same judge model and prompts as Phase 1 (AdaMem v4, LoCoMo v3). Primary metric: share with answer_score >= 4.
- Report per benchmark and pooled: accuracy and mean score against the three baselines and between configurations, with group bootstrap intervals (mark LoCoMo unreliable); per category; turns written per store; evidence stored; prompt tokens; LLM calls; latency including BGE and MLPs; distribution of live features compared with training.

## Limitations to carry into the report
- The Read MLP was trained with full stores; gating changes its inputs.
- Mixing was never tested offline: the Read MLP's labels and held-out results are for picking one memory, answered by that strategy's own pipeline.
- Mix always adds the MEM1 state, so it sends more context than RAG alone did.
- The held-out groups were already used once per MLP.