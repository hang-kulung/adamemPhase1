# AMA-Bench Phase 0 inspection

**Status:** inspection complete; no AMA loader, scoring, runner, or config code has been added. The official open-ended test JSONL was downloaded for local inspection.

## Scope and source

AMA-Bench’s real-world collection contains six agent domains and four memory capabilities: A (Recall), B (Causal Inference), C (State Updating), and D (State Abstraction). The selected source is the official `test/open_end_qa_set.jsonl` at [AMA-Bench on Hugging Face](https://huggingface.co/datasets/AMA-bench/AMA-bench). Local file: [`benchmarks/ama_bench/data/test/open_end_qa_set.jsonl`](../benchmarks/ama_bench/data/test/open_end_qa_set.jsonl).

- Episodes: 208; file size: 50,451,919 bytes.
- SHA-256: `45c36052e1520d87ad9de4114f71c9df42d4aac9cf158c0c353e800b653d65ff` (matches the published file checksum).
- Episode fields: `episode_id`, `task`, `task_type`, `domain`, `success`, `num_turns`, `total_tokens`, `trajectory`, `qa_pairs`.
- Trajectory steps carry `turn_idx`, `action`, and `observation`; QA entries carry a question, answer, and type. Episodes have 12 QA pairs each (2,496 total).
- The local JSONL includes gaming and embodied data as well as tool-centric domains; selection must filter intentionally rather than ingest every row.

## Episode distribution

| Domain | Task type(s) | Episodes |
|---|---|---:|
| Game | babaisai 6; crafter 6; minihack 6; 2048 6; candy_crush 6 | 30 |
| EMBODIED_AI | alfworld 30 | 30 |
| OPENWORLD_QA | gaia_level1 10; gaia_level2 15; gaia_level3 5 | 30 |
| TEXT2SQL | spider2 51 | 51 |
| SOFTWARE | swebench 36 | 36 |
| WEB | webarena 31 | 31 |
| **Total** | | **208** |

QA type counts are A 839, B 596, C 647, and D 414 (2,496 total). The four types are present across the benchmark; the question type should be preserved in each query’s metadata for breakdowns.

## Input representation and length

The upstream interface serializes each step as `Step {turn_idx}:`, `Action: {action}`, and `Observation: {observation}`, with a blank line between steps. It passes the resulting complete trajectory and task description to memory construction. For open-ended QA, it retrieves context, then asks one direct, concise question and supplies the reference answer to an LLM judge. The upstream judge checks factual correctness, completeness, and relevance, and returns a binary yes/no score. Its default judge config names Qwen/Qwen3-32B. Upstream source: [AMA-Bench GitHub](https://github.com/AMA-Bench/AMA-Bench).

The following counts use that upstream serialization and a locally cached Qwen2.5 tokenizer; these are measurement-only token counts, not model inference. Values are `[minimum, median, 90th percentile, maximum]` across episodes. “Under 32K” means strictly fewer than 32,768 serialized tokens.

| Domain | Turns | Serialized Qwen tokens | Episodes under 4K / 8K / 16K / 32K |
|---|---|---|---|
| Game | 9 / 100 / 296 / 525 | 2,915 / 14,848 / 30,397 / 39,166 | 1 / 9 / 17 / 27 |
| EMBODIED_AI | 64 / 144 / 150 / 150 | 11,035 / 25,897 / 38,625 / 64,456 | 0 / 0 / 7 / 23 |
| OPENWORLD_QA | 15 / 41 / 62 / 91 | 78,850 / 209,663 / 663,213 / 1,134,505 | 0 / 0 / 0 / 0 |
| TEXT2SQL | 9 / 27 / 27 / 27 | 496 / 8,308 / 14,247 / 17,764 | 7 / 25 / 48 / 51 |
| SOFTWARE | 47 / 92 / 162 / 211 | 27,526 / 62,303 / 84,172 / 91,776 | 0 / 0 / 0 / 1 |
| WEB | 10 / 31 / 31 / 31 | 11,718 / 36,486 / 62,608 / 203,130 | 0 / 0 / 7 / 15 |

Per-step observations have a long tail: median length is 487 characters (159 Qwen tokens), p99 is 30,047 characters (10,656 tokens), and the maximum is 1,128,164 characters (908,139 tokens). The maximum episode is 1,134,505 serialized tokens. Any initial pilot must select by tokenizer-measured full serialized length, and implementation must never silently truncate source records. The current Qwen wrapper tokenizes prompts without an explicit truncation/chunking policy; very long single observations therefore need explicit handling before model evaluation. The existing embedding path also uses a 512-token truncation cap, so it will not embed the full content of long steps without segmentation.

## Fit with the AdaMem runner

The existing `TaskSession`/`Turn` schema supports ingest and query roles, query expected answers, and metadata. The runner’s query role does not write query turns back to memory. The existing task type can represent tool use. AMA actions and observations can therefore be represented losslessly as ingest text, then queried with the source questions and expected answers. The legacy tool replay helper is not appropriate: it replays tool calls from the runner’s separate `available_tool_calls` format, while this integration stores recorded action/observation text and does not execute tools.

Before implementation, settle a stable episode-to-session ID, QA-to-query ID mapping, domain/type filters, source checksum manifest, and exact token cap. Preserve original action and observation strings verbatim. Store domain, task type, question type, and episode metadata for scoring slices. Keep judge scoring separate from the existing LoCoMo F1 scorer; do not present lexical F1 as AMA’s official semantic correctness score.

## Recommended first pilot

Use a deterministic 20-episode pilot drawn from **TEXT2SQL and WEB**, including WebArena because it is recorded web action/observation interaction and directly exercises tool-centric memory. At a strict 32,768-token serialized-trajectory cap, TEXT2SQL contributes all 51 eligible episodes and WEB contributes 15; a 20-episode mixed sample is feasible. Keep GAIA and SWE-bench out of this short-context pilot: none of the 30 GAIA episodes and only one SWE-bench episode fit under 32,768 tokens. They can be a later long-context tier with explicit context-capacity and cost reporting. Exclude gaming and embodied environments from this tool-centric first pilot.

Within the 20, sample across both domains and retain all four QA types where available; report scores by domain and type as well as the aggregate. Fix the episode IDs and seed in the manifest so all strategies see identical episodes/questions. Do not filter by episode success unless the plan explicitly chooses that rule; the supplied test split has a `success` field and selection on it could bias the set.

## Current implementation constraints

- `QwenBackend.generate` builds the full prompt and tokenizes it without truncation. A single enormous observation can exceed model context before the agent stores or answers from it.
- RAG and Episodic embed stored text using the project embedder; the default BGE tokenizer cap is 512 tokens. Retrieval may therefore index only a prefix of a long action/observation even if full text remains in the memory store.
- Episodic reflection combines multiple full observations into one LLM prompt at its configured interval, which can exceed context.
- MEM1 sends the full new observation to its summarization prompt, then keeps a bounded working state; large observations can exceed context before compression.
- The current session input schema can carry episode/domain/type metadata and expected answers, but the planned benchmark-specific data loading, manifesting, binary judge scoring, and resume/checkpoint semantics still need implementation.

## Validation completed

- Existing regressions passed: `tests/test_locomo.py` (5), `tests/test_runner_roles.py` (7), `tests/test_scoring_v2.py` (2), `tests/test_mab.py` (5), `tests/test_mab_metrics.py` (5), and `tests/test_prompt_hooks.py` (4).
- Isolated mock LoCoMo smoke passed using `/tmp/ama_phase0_locomo.yaml`; all three selected windows completed and generated read/write/importance datasets under `/tmp/ama_phase0_locomo_data_mock`. Existing experiment outputs were not used or overwritten.
- No real model inference was run. No package was installed. The AMA dataset was added only for inspection.

## Phase 0 decision gate

Inspection supports a pilot, with the above scope and 32,768-token limit. No Phase 1 implementation has begun. Review this report and explicitly approve Phase 1 before loader/schema/manifest implementation.
