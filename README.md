# AdaMem Phase 1 — Environment Scaffold

Pilot-scale implementation of the Phase 1 plan: three independent memory
agents (Flat RAG, Episodic + Reflection, MEM1-style) run under a shared
task-first experiment loop, with comprehensive raw-artifact logging and a
label-generation pipeline that produces the Read MLP / Write-Back MLP /
Importance Scorer datasets **without any additional model calls**.

## Status

This has been smoke-tested end-to-end with `MockBackend` (no GPU/network
required) — confirms the full pipeline mechanics work: schema → agents →
tool replay → logging → evaluation → comparison → label generation. It has
**not** been run against real Qwen2.5-7B yet (no GPU in this environment).

## Quick start (pilot, mock backend)

```bash
pip install numpy pyyaml
python scripts/run_pilot.py
```

This runs 3 synthetic sessions × 3 strategies × 1 seed, writes full raw
artifacts to `experiments/raw/`, comparisons to `experiments/processed/`,
an SQLite index to `db/experiments.sqlite`, and the three labeled datasets
to `datasets/{read_mlp,write_mlp,importance_scorer}/`.

## Switching to real Qwen2.5-7B

1. `pip install torch transformers bitsandbytes accelerate`
2. In `scripts/run_pilot.py`, remove the line
   `config["_backend_override"] = "mock"`.
3. Replace `benchmarks/pilot_synthetic.py` sessions with a real
   LoCoMo/LongMemEval/ToolSandbox/AgentBench loader that emits
   `schema.task_session.TaskSession` objects (see that module's docstring
   for the contract).
4. Run on a machine with a CUDA GPU (RTX 3060 6GB minimum, per
   `configs/phase1_pilot.yaml`'s `quantization: 4bit` setting).

See `llm/qwen_wrapper.py` for the exact hidden-state extraction recipe
(decoupled teacher-forced forward pass — needed for Importance Scorer
training data).

## Directory structure

```
configs/            frozen experiment config (pilot + will hold full-scale later)
schema/              canonical TaskSession representation
agents/              RAGAgent, EpisodicAgent, MEM1Agent (independent, shared interface)
llm/                 Qwen wrapper (real + mock backends)
tools/               deterministic tool replay
runner/              task-first experiment loop (session -> seed -> strategy)
logging_/            raw artifact writer (checkpoints every turn)
evaluator/            exact-match / LLM-judge / retrieval / efficiency metrics
comparison/          winner-rule comparison engine
labeling/            Read MLP / Write MLP / Importance Scorer label generators
db/                  SQLite index over raw artifacts (query layer, not source of truth)
benchmarks/          benchmark loaders (currently: pilot_synthetic.py only)
experiments/raw/     one directory per (benchmark, session, strategy, seed) run
experiments/processed/  comparison results
datasets/            generated MLP training datasets
scripts/run_pilot.py entry point
```

## Known open items (flagged, not yet solved)

- **Compute feasibility at full scale** is intentionally NOT addressed here —
  per instruction, this pass is pilot-scale-first. Before scaling
  `configs/*.yaml` session/seed counts up, do a timing pilot on real
  hardware and extrapolate.
- **WRONG_STORE label is structurally unavailable in Phase 1.** Because RAG
  and Episodic run as fully independent agents with independent stores (per
  the plan's "no cross-contamination" rule), a memory written to RAG can
  never be observed being retrieved from the Episodic store, or vice versa —
  there's no counterfactual to check. `labeling/write_mlp_labels.py`
  produces `USED_CORRECTLY` / `RETRIEVED_BUT_ANSWER_WRONG` / `NOT_USED`
  labels only; true `WRONG_STORE` evidence requires Phase 2 heterogeneous
  sessions where both stores coexist simultaneously. Flagged in that
  module's docstring and in its `metadata.json` output.
- **`highest_retrieval_weight` / `retrieval_confidence` features (Write MLP)**
  are placeholders (`None`) until the Read MLP is trained — the proposal
  itself defines these as Read-MLP-derived features, so they can only be
  backfilled after Stage 11 (Read MLP training) completes.
- **Judge is self-backbone** (documented limitation, per your instruction to
  keep it simple for now — see `configs/phase1_pilot.yaml` → `judge.known_limitation`).
- **Session-level train/val/test splitting is not yet implemented** — needed
  before any MLP training to satisfy the plan's leakage-prevention rule
  (§38). Add before Stage 14 (pilot dataset-quality check) / before real
  training begins.
