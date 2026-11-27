# MemoryAgentBench Phase 0 inspection

## Scope and source snapshot

Inspected the Hugging Face dataset `ai-hyz/MemoryAgentBench` at revision `7ea066982b140a19337e17e60d45d4076e042faf` and upstream repository commit `538026089d1a8a8eff05121d0db89b388f360eba` (shallow checkout at `/tmp/memoryagentbench-upstream`) on 2026-11-22. The local dataset copy is re-serialized Parquet in `benchmarks/memoryagentbench/data/`; its hashes and source revisions are listed in `data/manifest.json`. The dataset has four splits and 146 rows total:

| Split | Rows |
|---|---:|
| Accurate_Retrieval | 22 |
| Test_Time_Learning | 6 |
| Long_Range_Understanding | 110 |
| Conflict_Resolution | 8 |

The pilot uses only `Conflict_Resolution`. Its rows are ordered as four multi-hop contexts (`mh`) at 6K, 32K, 64K, and 262K, followed by four single-hop contexts (`sh`) at the same lengths. Each context has 100 questions and 100 answers.

## Conflict_Resolution row inventory

Token counts below use the locally cached `Qwen/Qwen2.5-0.5B-Instruct` tokenizer, with no special tokens. They are measurements of the raw `context` field, not upstream GPT tokenizer counts or prompt lengths. Upstream labels context limits as 6000 and 32768 tokens in its YAML; the Qwen counts differ, so the labels are not interchangeable with this tokenizer's counts.

| Row | `metadata.source` | Task | Nominal context limit | Characters | Qwen tokens | Questions |
|---:|---|---|---:|---:|---:|---:|
| 0 | `factconsolidation_mh_6k` | multi-hop | 6K | 26,157 | 6,888 | 100 |
| 1 | `factconsolidation_mh_32k` | multi-hop | 32K | 136,565 | 37,476 | 100 |
| 2 | `factconsolidation_mh_64k` | multi-hop | 64K | 273,473 | 75,719 | 100 |
| 3 | `factconsolidation_mh_262k` | multi-hop | 262K | 1,118,123 | 317,927 | 100 |
| 4 | `factconsolidation_sh_6k` | single-hop | 6K | 26,157 | 6,888 | 100 |
| 5 | `factconsolidation_sh_32k` | single-hop | 32K | 136,565 | 37,476 | 100 |
| 6 | `factconsolidation_sh_64k` | single-hop | 64K | 273,473 | 75,719 | 100 |
| 7 | `factconsolidation_sh_262k` | single-hop | 262K | 1,118,123 | 317,927 | 100 |

The required 6K and 32K contexts do exist. SH and MH rows at each context length contain the **same context bytes** and differ in their question/answer lists. Contexts at different lengths have different fact lines (zero shared complete lines in the checked pairs), so the natural grouping for leakage-sensitive splits is one group per context length, shared by its SH/MH pair. A context digest can provide a stable group key.

## Data structure and identifiers

All rows have `context: string`, `questions: list[string]`, `answers: list[list[string]]`, and a `metadata` struct. In these eight rows each answer is a one-element alias list; preserve the nested list shape so a future row with multiple aliases remains representable.

The metadata keys are `demo`, `haystack_sessions`, `keypoints`, `previous_events`, `qa_pair_ids`, `question_dates`, `question_ids`, `question_types`, and `source`. In the FC rows, all fields except `qa_pair_ids` and `source` are null. `qa_pair_ids` has 100 entries such as `factconsolidation_sh_6k_no0`; `source` identifies the hop type and context length. These values provide the hop/context labels without guessing from question wording.

Contexts begin with a short header and then numbered facts, from `0.` through the final serial. The 6K contexts have 455 numbered facts, the 32K contexts 2,310, 64K contexts 4,580, and 262K contexts 18,332. The questions ask about entities/relations in that pool; the intended conflict rule is to use the fact with the greatest serial number.

There are no gold evidence positions. `previous_events` is null in the FC rows and no explicit pre-edit answer field is present. The numbered context may contain earlier conflicting facts, but mapping each query to its exact old/new fact is not supplied as structured data. Do not create stale-answer labels by guessing. For AdaMem query turns, empty evidence lists are valid: `TaskSession.validate()` accepts them and `retrieval_metrics()` returns null metrics. The runner currently skips retrieval-metric computation when the evidence list is empty. Evidence-dependent label columns would therefore be uninformative unless separately flagged or given an alternate availability signal.

## Three data examples

These are literal question/answer pairs from the FC rows; each gold answer is represented as a one-element list.

| Source | Question | Answer |
|---|---|---|
| `factconsolidation_mh_6k` | What is the country of citizenship of the spouse of the author of Our Mutual Friend? | Belgium |
| `factconsolidation_sh_6k` | Which sport is goaltender associated with? | pesäpallo |
| `factconsolidation_sh_32k` | What position does Vernon Davis play? | defensive end |

## Upstream protocol, prompts, chunks, and metric

Upstream `ConversationCreator` turns one context into chunks, then pairs questions and answers by index. FC aliases remain nested through this path. The FactConsolidation memorization wrapper presents the context as a pool of facts to retain. Its query template tells the model that facts have serial numbers, later serials take precedence, and the answer should be concise and based only on the pool; it includes a worked example. This is stronger task instruction than AdaMem's current generic query prompt. Upstream uses an assistant-style memorization wrapper around each chunk; AdaMem's Phase 3 hook adds only the freshness rule to query prompts, while leaving ingest prompts unchanged.

The upstream FC YAMLs set `chunk_size: 4096` (including 6K and 32K). The upstream chunker uses NLTK sentence segmentation and `tiktoken.encoding_for_model("gpt-4o-mini")`, then packs sentences by their separately counted token totals. It is sentence-aware, not fact-aware, and does not track fact serials as chunk boundaries. Since joining the sentences is not included in its token budget, re-encoding the joined chunks can exceed 4096 tokens (up to 4,333 in the selected rows). AdaMem's loader uses the same chunking approach.

Upstream maps Conflict Resolution to `substring_exact_match`. It lowercases, strips ASCII punctuation, removes the articles `a`, `an`, and `the`, and collapses whitespace; a normalized gold alias must occur as a substring of the normalized prediction. For nested answer aliases, it flattens the aliases and takes the maximum match. `exact_match` is also computed as a diagnostic, using equality after the same normalization. Thus FC should use substring matching as its primary binary success metric; strict exact match should remain diagnostic.

## AdaMem compatibility findings

- `TaskSession` and `Turn` already support `role="ingest"` and `role="query"`. Query turns can follow all ingest turns and have empty evidence lists.
- `Turn.expected_answer` accepts arbitrary values, so the loader can store a canonical string and keep the complete aliases in metadata without schema changes.
- `evaluate_turn()` dispatches on `turn.metadata["metric"]`; adding `mab_match` needs one new scorer and one dispatch branch. The shared runner already avoids query write-back and preserves RAG, Episodic, and MEM1.
- RAG and Episodic both use the shared `query_prompt`; MEM1 builds a separate query prompt. A query-only FC rule must reach all three without altering LoCoMo's default prompt string.
- Phase 3 adds `metadata["query_instruction"]` to FC query turns only. RAG, Episodic, and MEM1 insert the freshness rule before the memory; no ingestion prompt changed. Golden tests verify that default LoCoMo prompts are byte-identical.
- With the selected 6K/32K rows, RAG/Episodic retain whole ingest text, but the cached BGE model has `max_seq_length=512` and truncates the embedding input: both 6K chunks and 8 of 9 32K chunks exceed that limit. The full chunk text remains stored and can still be returned to the reader.
- MEM1 sends each whole chunk into its observation prompt, then caps its rewritten memory state at 512 whitespace-separated words. This state limit will discard some facts by design. The longest observed chunk is 5,007 Qwen tokens; with the 32K context model limit of 32,768, one chunk plus state fits. Five retrieved chunks in the measured RAG query prompt used 24,952 Qwen tokens; five chunks in an Episodic reflection prompt used 24,853, below the same limit in this pilot sample.
- The current importable dataset path was initially shadowed by the repository's empty `datasets/` namespace. Installing Hugging Face `datasets` made loading possible; the dataset was fetched and cached successfully.
- Existing output paths `experiments_locomo_dev_mock/` and `datasets_locomo_dev_mock/` already existed. The Phase 0 LoCoMo mock was therefore run with an isolated `/tmp` config rather than overwrite those folders.

## Local data files and checksums

The following are re-serialized Parquet files generated from the downloaded HF Arrow cache. SHA-256 hashes are in `data/manifest.json`.

| File | Bytes | SHA-256 |
|---|---:|---|
| `Accurate_Retrieval.parquet` | 19,776,982 | `f5dbd2babbd2a19aa1c67bb4e77fb8a01fe1432cf5e3d2bbaf0c4e1873cc572e` |
| `Test_Time_Learning.parquet` | 3,903,122 | `29e365807557f66ede9cd99c9b0b22f720b4821fc432f7dab241a6b1c948e2c9` |
| `Long_Range_Understanding.parquet` | 48,662,727 | `019740bd685968563575e4f1c915728f6c87f444ae549c57c75dfa00d5b18c91` |
| `Conflict_Resolution.parquet` | 1,282,314 | `786981ca2692b2d5fa05503ec235f1a226a7d63fea44d5dd9b4b0e4fdb49e996` |

## Commands and results

- `python tests/test_locomo.py` — passed all five checks.
- `python tests/test_runner_roles.py` — passed all seven checks.
- `python tests/test_scoring_v2.py` — passed both checks, including the rescore/analyze regression.
- `python scripts/run_locomo.py --config /tmp/adamem_phase0_locomo.yaml --mock` — completed one window (`locomo_conv-26_s18`), all three strategies evaluated, and read/write/importance label files generated under `/tmp/adamem_phase0_datasets_mock/`. `retrieval.json` and the standard run artifacts exist for each strategy. The pre-existing LoCoMo mock directories were left unchanged.

## Phase 0 decisions to carry forward

1. **Resolved for Phase 1:** use upstream's 4096-token chunk budget and its GPT-4o-mini tiktoken encoding with sentence-aware packing. `tiktoken` was installed in the active environment after approval; NLTK was already installed, and the loader fetches `punkt`/`punkt_tab` tokenizer data if they are absent.
2. **Resolved for Phase 3:** add the serial-number freshness rule alone as a per-query optional instruction. Do not reproduce the full upstream template. The default LoCoMo prompt is unchanged.
3. No gold evidence positions are supplied. Decide whether to add an evidence-annotated flag and whether evidence-dependent label fields should be emitted, blanked, or otherwise marked for MAB. This requires changes to labeling outputs and is not implemented here.
4. **Resolved for Phase 1:** a context hash groups identical SH/MH rows for `conv_id`.
5. **Resolved for Phase 1:** use upstream's sentence chunker. The repository has no dependency manifest, so `tiktoken` is a runtime requirement documented by the loader error; pyarrow is only needed when reading Parquet (the standard-library JSON export avoids it).
6. Existing AdaMem episodic retrieval scores combine differently scaled components; the comparison remains confounded until the previously proposed normalization change is approved. No episodic change was made in Phase 0.
