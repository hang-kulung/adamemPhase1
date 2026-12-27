# Episodic v2: what changed and how to use it

Date: 2026-12-27. Status: **built and tested without a real model. No real Qwen run yet, so we don't know its accuracy.** Not committed yet.

## On main (added when v2 was merged)

V2 was written before main moved to the Phase 1 agent models. The logic is unchanged (ratings, trigger at 75, weights, decay, cache). What differs on main:

- **Prompts:** answers and reflections use main's tagged format with a prefilled `<output>`, because the plain base Qwen2.5-7B has no trained chat tokens. A summary is stored only if the model closes the tag.
- **7B runs:** use `python scripts/run_agent_benchmarks.py --strategies episodic`. Add `--full` for the whole benchmarks, or `--variant agents_chunk512 --benchmarks mab` for MAB with 512-token chunks. The v2 settings for these runs are in `configs/agent_models.yaml`.
- **`--strategy`** now works in all four runners, not only LoCoMo.
- **To reproduce the previous version**, check out commit `0535eb3`.

The test counts and the retrieval table below were measured on the original branch.

## In short

- Episodic scored about 13 points below RAG on LoCoMo and AdaMem (judged 7B runs).
- The main cause was **recency bias**: being new counted as much as matching the question, so older messages with the answer were often missed.
- We built a new version, **Episodic v2**, closer to the original paper (Generative Agents, Park et al. 2023) and its released code.
- The benchmark scripts now run **only v2**. The previous version is unchanged in `agents/episodic/`, for reference.
- RAG and MEM1 are unchanged.

## What is different

| | Previous | v2 |
|---|---|---|
| **Importance** | Hand-written rules | Qwen rates each message from 1 to 10 |
| **Summary (reflection)** | Every 5 messages | When ratings since the last summary add up to 75 |
| **Weights** (recency / relevance / importance) | 0.34 / 0.33 / 0.33 | 0.5 / 3 / 2, from the authors' code |
| **Recency** | Linear | Drops by 1% per newer memory (0.99) |
| **Repeated work** | Done again each time | Ratings and summaries are saved and reused |

Unchanged: one message is one memory, the top 5 memories are used to answer, and memory resets for every session.

## How v2 works

1. **Store:** each message is saved, and Qwen rates how important it is to remember.
2. **Summarize:** when the ratings reach 75, one call summarizes the messages since the last summary, keeping names, numbers, dates, decisions and changes. The total then restarts at 0.
3. **Search:** for each question, every message and summary is scored, and the best 5 go to the model.

## LLM calls to build memory (full benchmarks)

| Previous Episodic | Episodic v2 | MEM1 |
|---|---|---|
| 6,511 | about 9,350 (estimate) | about 34,400 |

Most v2 calls return just one number. The estimate assumes ratings average 5. Each run prints how many calls were new and how many were reused; report both.

## How to run

```bash
python scripts/run_locomo.py --config configs/phase5_locomo_episodic_v2_7b.yaml --strategy episodic
python scripts/run_adamem.py --config configs/phase5_adamem_episodic_v2_7b.yaml
python scripts/run_mab.py    --config configs/phase5_mab_episodic_v2_7b.yaml
python scripts/run_ama.py    --config configs/phase5_ama_episodic_v2_7b.yaml
```

Add `--mock` to check the setup without a model. Mock scores mean nothing.

- **Fill in the MEM1 model path first.** `configs/mem1_models.yaml` still has a `REPLACE_WITH_...` placeholder, which stops every real 7B run, even Episodic alone.
- **These are the full sets:** 1,111 LoCoMo questions, 646 AdaMem tasks, 400 MAB questions, and all AMA episodes within the token limit.
- **Only LoCoMo has `--strategy`.** The others run all three strategies, unless you shorten `strategies` in a copy of the config.
- **Old configs with Episodic in them stop with a message.** Use the `phase5_*` ones.
- **Don't mix old and new results.** Both are named `episodic`; v2 runs have `_episodic_version: episodic_v2` in `config.json`.
- **Keep `outputs/episodic_cache/`** if you want later runs to reuse ratings and summaries. Git ignores it.

## What we tested

| Check | Result |
|---|---|
| Automated tests | 321 passed, 11 skipped, 0 failed |
| Mock runs: 4 benchmarks + pilot script | All finished |
| Previous Episodic, RAG, MEM1, old configs | Identical to commit `e814f85` |
| Saved results in `outputs/` | Untouched |

On the test computer, MAB and AMA needed temporary workarounds for a missing package (`nltk`) and tokenizer. Running all test files in one `pytest` command can crash while loading PyTorch on that computer. The original commit does this too; running the files in smaller groups works.

**Does it find the right messages?** Share of questions with all needed messages in the top 5, using **made-up ratings and summaries** and a small stand-in embedding model:

| | LoCoMo (1,203 questions) | AdaMem (596 questions) |
|---|---|---|
| RAG | 80.1% | 47.1% |
| Previous Episodic | 50.5% | 21.3% |
| **Episodic v2** | **77-81%** | **41-43%** |

This is not answer accuracy. V2 may still trail RAG, especially on AdaMem.

## What to say in the paper or report

Call it **"episodic memory with importance-triggered summaries, based on Generative Agents"**, not an exact implementation. State these differences:

- Reflections are summaries, not questions and insights.
- The trigger is 75, not 150, because our sessions are shorter.
- The rating prompt asks about importance, with examples that fit our data, not "poignancy".
- A summary's importance is the average of its messages, not an LLM rating.
- Weights come from the authors' code (0.5 / 3 / 2); the paper's text says 1 / 1 / 1. We saw offline results for both before choosing.
- Newer memories score higher, as the paper says. The released code appears to do the opposite.
- Recency counts from when a memory was stored, not when it was last used.

## Still to do

1. **Rate about 200 messages with the real Qwen 7B.** It is the base model, not Instruct, so check that ratings are readable, that they vary, and how long each takes.
2. Run the full benchmarks and judge them.
3. Compare with RAG and MEM1 only on the same questions, model and settings.

## Where things are

| What | Where |
|---|---|
| v2 code | `agents/episodic_v2/agent.py`, `agents/episodic_v2/llm_cache.py` |
| v2 configs | `configs/phase5_*_episodic_v2_7b.yaml` (full), `configs/phase5_*_dev.yaml` (small, now the default) |
| v2 tests | `tests/test_episodic_v2.py` |
| Offline check | `scripts/eval_episodic_retrieval.py` |
| Full diagnosis | `docs/EPISODIC_MEMORY_DIAGNOSIS_REPORT.md` |
| Previous version | `agents/episodic/` |

Also fixed: the full AdaMem set crashed while loading on macOS (`benchmarks/adamem.py`).
