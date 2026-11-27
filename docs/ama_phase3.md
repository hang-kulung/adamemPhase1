# AMA-Bench Phase 3: prompt and ingest audit

## Query instruction

The shared query prompt tells the model to answer “in a few words.” AMA has many multi-item and explanatory answers, including a median of 55 words for Type D in the inspected data. Applying that short-answer wording unchanged risks dropping required list items or reasoning detail. The upstream AMA answer instruction asks for a direct, concise answer, without the same few-words constraint.

The existing backward-compatible `query_instruction` hook already reaches RAG, Episodic, and MEM1. Added an AMA-specific instruction to each AMA query’s metadata asking for concise answers that include all requested facts/items. The shared prompt builder and default remain unchanged. `tests/test_prompt_hooks.py` retains a golden assertion for the byte-identical LoCoMo default; a new AMA test checks that the instruction reaches all three agents.

## Long-input behavior found

| Path | Behavior | Truncation/context risk |
|---|---|---|
| RAG ingest | Stores the full `turn.observation` in its memory store, then embeds it. | BGE SentenceTransformer silently truncates embedding input at its 512-token `max_seq_length`; late parts of large tool outputs do not affect that turn’s vector. Full text remains stored and can be returned after retrieval. No segmentation is performed. |
| Episodic ingest | Stores the full observation in SQLite, then embeds it. | Same silent 512-token embedding truncation; full text remains stored. Every five ingested turns, reflection joins five full observations into a prompt. No truncation/chunking is applied before generation. |
| MEM1 ingest | Sends the full observation in the state-rewrite prompt for every ingest turn. | No application-level truncation before Qwen generation. MEM1 then asks for a state under 512 words and `_cap` keeps the last 512 whitespace-separated words if the model returns more. This is intentional state compression, with a possible tail-only hard cap. |
| Qwen ingest hidden state | Runner calls `extract_hidden_state("", turn.observation)` on each ingest. | Qwen tokenization has no explicit truncation or chunking. An over-context observation can fail during the model forward pass. |
| Qwen generation | `generate()` tokenizes the complete chat prompt and calls `model.generate()`. | No explicit truncation or chunking. A reflection, MEM1 observation prompt, or retrieved query context can exceed model context and fail. |

The cached Qwen2.5-0.5B config reports `max_position_embeddings=32768`; its tokenizer advertises a larger maximum, which must not be treated as the model’s usable context. The Phase 1 cap counts the serialized trajectory plus task header, but it does not reserve generation tokens or prompt overhead. In particular, one selected episode is at 32,404 tokens; retrieval plus query formatting can push a prompt beyond the model limit. The cap is therefore an episode-selection filter, not a guarantee that every generated prompt fits.

The upstream full-episode size cap also does not protect against extremely long individual observations for later configurations with larger episode budgets. No truncation or context-management fix was made in this audit, as required by the plan.

## Validation

- `python -m pytest tests/test_ama.py -q`: 9 passed, 1 skipped (optional cached-tokenizer data test).
- `python tests/test_prompt_hooks.py`: passed, including the byte-identical LoCoMo prompt golden check.
- `python tests/test_locomo.py`: passed; `python tests/test_runner_roles.py`: passed.
- The Phase 1 and Phase 2 code paths and agent observation behavior were inspected; no model inference was run.

## Phase 3 gate

Prompt instruction and ingestion audit are complete. The length and context risks are documented; remediation choices remain for review before Phase 4. The next phase is AMA config and mock runner integration.
