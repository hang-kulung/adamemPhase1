# MemoryAgentBench Judge Report: RAG vs Episodic (answer-only, judge prompts v1)

Source: `mab_output/judge_out_full/mab_judge_selene-1-mini-llama-3.1-8b_mab_judge_prompts_v1/`
(`items.jsonl`, `run_info.json`). Analysis output: `mab_judge_full_analysis/`
(`analysis_mab_judged.txt`, `.json`, `questions_merged.csv`), produced with
`--evidence deterministic`.

All numbers are computed from `items.jsonl` (real model, not mock). The judge is real; the
**context call was not run** (see §1.2). Context evidence in this report is the deterministic
`gold_in_context` / `target_fact_retrieved` / `stale_in_context` diagnostics, not a judge score.

## 1. Setup

### 1.1 Run

| Item | Value |
|---|---|
| Judge model | `AtlaAI/Selene-1-Mini-Llama-3.1-8B`, rev `427792f1`, 4-bit (NF4, fp16 compute), Tesla T4 ×2 |
| Judge prompts / cutoffs | `mab_judge_prompts_v1` / `mab_judge_cutoffs_v1` (correct >= 4, partial >= 2; context answerable >= 4) |
| Judge calls | **answer call only** (`--calls answer`); no context call |
| Agent under judgment | Qwen2.5-7B base, 4-bit, temperature 0, BGE-small-en-v1.5 embeddings (saved `config.json`) |
| Strategies | Flat RAG, Episodic (MEM1 was not judged; Episodic has no reflections) |
| Data | 4 sessions × 100 questions × 2 strategies = **800 items**, seed 1337 |
| Sessions | `mab_fc_sh_6k_r4`, `mab_fc_sh_32k_r5`, `mab_fc_mh_6k_r0`, `mab_fc_mh_32k_r1` (sh = single-hop, mh = multi-hop; 6k/32k nominal context) |
| Independent contexts | **2**: `mab_context_e46cb14b53eedd71` (6k) and `mab_context_2a44d6ad3264a775` (32k); the sh/mh sessions of one length share the fact list |
| Judge calls executed | 737 answer calls (abstain/no-answer skip call 1); 59 abstain + 4 no-answer |
| Parse failures | 0 answer, 0 context |
| Answer format | `format_ok` 98.0% RAG / 100% Episodic; 6 RAG format failures (4 empty/no-answer in `sh_32k`, 2 unclosed/truncated answers in `mh_32k`) |

### 1.2 Why answer-only

A context-call sample on `mab_fc_sh_6k_r4` was run first. With `ctx_budget_tokens=26000` the
context prompt is **7,913–7,927 tokens**, while the model's tokenizer reports a **4096** maximum
(`4378 > 4096` warning). The judge returned `ctx_score=0` for 76 of 81 items and
`gold_in_context=True` for all 81; `gold_in_context` vs judged context support agreed on only
3–4%. The excerpts did contain the gold (verified). The three context successes all had the gold
at 4–5.5% of the excerpt text; failures were spread. This is the prompt §6 risk ("an 8B judge may
be unreliable at finding one fact among hundreds; use the deterministic cross-check"), so the full
run uses the deterministic evidence and does not run the 26k context call. `ctx_score`/`ctx_class`
are absent by design and are **not** comparable to the LoCoMo/AdaMem context scores.

Abstentions and empty answers are counted as incorrect (score 0) in the "all items" numbers below.

## 2. Headline results (all 400 questions per strategy)

| Metric | RAG | Episodic | Difference (RAG − Epi) |
|---|---|---|---|
| Judge answer correct (score >= 4) | **16.0%** (64) | **16.5%** (66) | −0.5 pp |
| Judge mean score (0–5, abstain = 0) | **0.82** | **0.84** | −0.02 |
| Judge mean score, answered only | 0.90 (367) | 0.91 (370) | |
| Strict substring success (`mab_match_v1`) | **15.8%** | **16.8%** | −1.0 pp |
| Strict exact match (`exact_match`) | 11.0% | 12.0% | |
| Abstain rate | 7.25% (29) | 7.50% (30) | |
| No-answer rate | 1.0% (4) | 0.0% (0) | |

Judge score distribution (counts 0..5):

| Strategy | n | 0 | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|---|---|
| RAG | 400 | 327 | 9 | 0 | 0 | 0 | 64 |
| Episodic | 400 | 327 | 7 | 0 | 0 | 0 | 66 |

The judge uses **0, 1 and 5 only**: 1 is used 16 times (2.0%) for intermediate-hop or vague
answers; 2–4 are never used. For a short-entity gold this is expected, but it means the judge has no
partial band in practice.

Paired comparison (same session, seed, question; 400 pairs):

| Metric | Value |
|---|---|
| Mean paired score difference (RAG − Epi) | −0.02, bootstrap 95% CI [−0.15, 0.11]; Wilcoxon p = 0.77 |
| Per-question on score | RAG higher 19, Episodic higher 19, tie 362 |
| Judge correct (>= 4) | both 50, RAG only 14, Episodic only 16, neither 320; exact McNemar p = 0.86 |
| Substring success | both 50, RAG only 13, Episodic only 17, neither 320; exact McNemar p = 0.58 |

**RAG and Episodic are statistically indistinguishable on this pilot.** The pooled intervals treat
questions as independent and are optimistic; there are only two independent contexts.

## 3. Per-session results (read these before the pooled numbers)

| Session | Subset | ctx | Judge mean R/E | Judge ≥4 R/E | Substring R/E | Abstain R/E |
|---|---|---|---|---|---|---|
| `mab_fc_sh_6k_r4` | single-hop | 6k | **1.50 / 1.50** | 30% / 30% | 30% / 31% | 0% / 0% |
| `mab_fc_sh_32k_r5` | single-hop | 32k | **1.41 / 1.66** | 28% / 33% | 27% / 33% | 6% / 5% |
| `mab_fc_mh_6k_r0` | multi-hop | 6k | **0.17 / 0.14** | 3% / 2% | 3% / 2% | 8% / 8% |
| `mab_fc_mh_32k_r1` | multi-hop | 32k | **0.21 / 0.07** | 3% / 1% | 3% / 1% | 15% / 17% |

- **Single-hop 6k** is the cleanest reader test: all chunks are retrieved (`coverage_trivial=1.00`)
  and the target/current fact is retrieved 100%, yet the strategies tie at 1.50 and only 30% of
  answers are correct. The failure is the **reader**, not retrieval.
- **Single-hop 32k** adds retrieval: the target/current fact is retrieved 61% (RAG) / 55%
  (Episodic); Episodic's judge mean is higher (1.66 vs 1.41) but the paired difference is not
  significant (10 vs 15 discordant pairs, p = 0.42).
- **Multi-hop is near the floor** (0.07–0.21, 1–3% correct): the model stops at an intermediate
  hop (score 1) or names an unrelated entity. Do not over-read these differences.

Per-session paired score differences (RAG − Epi): `sh_6k` 0.00 (1/1); `sh_32k` −0.25 (10/15,
p = 0.42); `mh_6k` +0.03 (1/0); `mh_32k` +0.14 (2/0). The same-direction check is **no** for
single-hop (6k tie, 32k Episodic higher) and **yes** for multi-hop (both RAG slightly higher).
There is no consistent strategy ordering.

## 4. By subset and context length

| Subset / ctx | Strategy | Judge mean | Judge ≥4 | Substring | Abstain | `gold_in_context` |
|---|---|---|---|---|---|---|
| sh / 6k | RAG | 1.50 | 30% | 30% | 0% | 1.00 |
| sh / 6k | Episodic | 1.50 | 30% | 31% | 0% | 1.00 |
| sh / 32k | RAG | 1.41 | 28% | 27% | 6% | 0.92 |
| sh / 32k | Episodic | 1.66 | 33% | 33% | 5% | 0.89 |
| mh / 6k | RAG | 0.17 | 3% | 3% | 8% | 1.00 |
| mh / 6k | Episodic | 0.14 | 2% | 2% | 8% | 1.00 |
| mh / 32k | RAG | 0.21 | 3% | 3% | 15% | 0.81 |
| mh / 32k | Episodic | 0.07 | 1% | 1% | 17% | 0.75 |

The judge mean tracks substring success closely at every length (the 0/5 scale makes
`mean ≈ 5 × success`). Multi-hop at 32k is the weakest cell; single-hop at 6k is the strongest.

## 5. Where the failures come from (deterministic evidence)

`target_fact_retrieved` is the **current/question-relevant** fact (single-hop only);
`gold_in_context` is the literal alias in the retrieved text (multi-hop falls back to it);
`stale_in_context` is an older fact retrieved without the current fact.

| Session | Strategy | `gold_in_context` | `target fact` | `stale` | Coverage trivial | Distinct sets | Distinct seq | Jaccard |
|---|---|---|---|---|---|---|---|---|
| sh_6k | RAG | 1.00 | 1.00 | 0.00 | 1.00 | 1 | 2 | 1.00 |
| sh_6k | Episodic | 1.00 | 1.00 | 0.00 | 1.00 | 1 | 2 | 1.00 |
| sh_32k | RAG | 0.92 | 0.61 | 0.13 | 0.00 | 44 | 99 | 0.46 |
| sh_32k | Episodic | 0.89 | 0.55 | 0.13 | 0.00 | 10 | 71 | 0.72 |
| mh_6k | RAG | 1.00 | n/a | n/a | 1.00 | 1 | 2 | 1.00 |
| mh_6k | Episodic | 1.00 | n/a | n/a | 1.00 | 1 | 2 | 1.00 |
| mh_32k | RAG | 0.81 | n/a | n/a | 0.00 | 53 | 99 | 0.46 |
| mh_32k | Episodic | 0.75 | n/a | n/a | 0.00 | 9 | 76 | 0.72 |

Answer score by target fact (single-hop):

| ctx | Strategy | target retrieved | target missing |
|---|---|---|---|
| 6k | RAG / Episodic | 1.50 / 1.50 | n/a |
| 32k | RAG | 1.72 | 0.92 |
| 32k | Episodic | 2.29 | 0.89 |

At 32k, having the current fact roughly doubles the score; Episodic's target-conditional score is
higher, but it retrieves the target less often (0.55 vs 0.61), so the overall difference is a wash.

Failure taxonomy with **deterministic evidence** (answer-only run):

| Group | n | correct w/ evidence | correct w/o evidence | evidence present, wrong | evidence present, abstained | evidence missing, abstained | evidence missing, wrong | format failure |
|---|---|---|---|---|---|---|---|---|
| RAG | 400 | 57 (14%) | 7 (2%) | **258 (65%)** | 22 (6%) | 7 (2%) | 43 (11%) | 6 (1%) |
| Episodic | 400 | 58 (14%) | 8 (2%) | **252 (63%)** | 20 (5%) | 10 (3%) | 52 (13%) | 0 |
| sh / 6k | 200 | 60 (30%) | 0 | 140 (70%) | 0 | 0 | 0 | 0 |
| sh / 32k | 200 | 46 (23%) | 15 (7%) | 62 (31%) | 5 (3%) | 6 (3%) | 62 (31%) | 4 (2%) |
| mh / 6k | 200 | 5 (3%) | 0 | 179 (90%) | 16 (8%) | 0 | 0 | 0 |
| mh / 32k | 200 | 4 (2%) | 0 | 129 (65%) | 21 (10%) | 11 (6%) | 33 (17%) | 2 (1%) |

Of the "evidence present, wrong" cases, the deterministic answer status is:

| Group | evidence-present wrong | of which outdated (older value) | other wrong |
|---|---|---|---|
| RAG | 258 | 83 (32%) | 175 (68%) |
| Episodic | 252 | 79 (31%) | 173 (69%) |
| sh / 6k | 140 | 123 (88%) | 17 (12%) |
| sh / 32k | 62 | 39 (63%) | 23 (37%) |
| mh / 6k | 179 | 0 | 179 (100%) |
| mh / 32k | 129 | 0 | 129 (100%) |

- **At 6k single-hop, the evidence is complete and the reader still fails**: 140 of 200 answers are
  `evidence_present_wrong`, and 88% of those answer the **older/real-world value**. This is the
  central MAB finding: fact consolidation fails at the reader, not at retrieval.
- **At 32k single-hop, retrieval also matters**: 28% of RAG and 34% of Episodic answers are
  `evidence_missing_wrong`; the target fact is retrieved only 61%/55%. Episodic's retrieval is
  worse, which offsets its higher target-conditional score.
- **Multi-hop** is not conflict-determined; "other wrong" is 100% (intermediate hop or wrong
  entity). `gold_in_context` is 1.00 at 6k, so this is a reasoning failure, not a retrieval miss.
- `correct_without_evidence` is small (7 RAG, 8 Episodic; all single-hop 32k). These are answers
  that happen to be right although the current fact was not retrieved; flag them in review, do not
  count them as retrieval successes.

## 6. Answer status and counterfactual handling

Deterministic `answer_status` per 100 questions:

| Session | Strategy | current | outdated | both | neither | abstained |
|---|---|---|---|---|---|---|
| sh_6k | RAG / Episodic | 30 / 31 | **59 / 61** | 0 / 0 | 11 / 8 | 0 / 0 |
| sh_32k | RAG / Episodic | 27 / 32 | 28 / 29 | 0 / 1 | 39 / 33 | 6 / 5 |
| mh_6k | RAG / Episodic | 3 / 2 | 0 / 0 | 0 / 0 | 89 / 90 | 8 / 8 |
| mh_32k | RAG / Episodic | 3 / 1 | 0 / 0 | 0 / 0 | 82 / 82 | 15 / 17 |
| **All** | RAG / Episodic | 63 / 66 | **87 / 90** | 0 / 1 | 221 / 213 | 29 / 30 |

The answer judge vs deterministic `answer_status` (judged rows):

| Status | RAG `uses_outdated` true / false | Episodic true / false |
|---|---|---|
| current | 0 / 63 | 0 / 66 |
| outdated | **81 / 6** | **82 / 8** |
| both | 0 / 0 | 1 / 0 |
| neither | 6 / 215 | 3 / 210 |

The judge flags the older value for **93% (RAG) / 91% (Episodic)** of deterministically outdated
answers. The 6/8 missed flags still score 0 and their reasons explicitly say "the real-world
value", so the score is right even when the boolean flag is not. There are a few false positives on
"neither" (6/3) and one `both`; review them in `questions_merged.csv`.

The counterfactual is the dominant failure mode: **178 of 800 answers (22%) match an older/real-world
value** (87 + 90 outdated, plus 1 both). At 6k single-hop, 59/61 of 100 answers are outdated despite
the current fact being in context.

## 7. Judge vs the deterministic substring scorer

| Strategy | n | both | judge only (≥4, no substring) | substring only (<4, substring) | neither | agreement |
|---|---|---|---|---|---|---|
| RAG | 400 | 62 | 2 | 1 | 335 | 0.99 |
| Episodic | 400 | 64 | 2 | 3 | 331 | 0.99 |

The judge agrees with `mab_match_v1` on 99% of items; for a short entity gold this is expected. The
eight disagreements are the interesting cases:

| Item | Judge | Substring | Reading |
|---|---|---|---|
| Episodic sh_32k q0021 | 0 | true | Answer "rugby union" is the **older** value; gold "rugby". Judge correctly penalizes; substring over-credits. |
| Episodic sh_32k q0032 | 5 | false | Answer "Catholic Church" is the **older** value; gold "Catholicism". **Judge false positive on a counterfactual.** |
| Episodic sh_32k q0046 | 5 | false | "Terrence Dicks" vs gold "Terrance Dicks" (spelling). Judge correct; substring too strict. |
| Episodic sh_32k q0090 | 0 | true | Verbose answer contains the gold "United States of America" but the judge says it does not. **Judge false negative on a verbose answer.** |
| RAG sh_32k q0040 | 5 | false | "ABC" alias of "American Broadcasting Company". Judge correct. |
| Episodic sh_6k q0081 | 0 | true | Answer is exactly the gold "Elizabeth II"; the judge's reason invents the older value "mikhail gorbachev". **Judge false negative.** |
| RAG sh_6k q0076 | 5 | false | "Shinzo Abe" vs "Shinzō Abe" (accent). Judge correct. |
| RAG sh_6k q0081 | 0 | true | Same q0081 as above; **judge false negative.** |

The judge adds alias, accent, spelling and outdated-value handling beyond substring, but it also has
clear errors (q0032, q0081, q0090). These are the cases to include in calibration.

The 16 score-1 answers are mostly multi-hop intermediate hops or vague answers, for example
"United States of America" when the final gold is a city, "Christianity" when the gold is
"Church of Greece", or "Microsoft" when the gold is "North America". Score 1 is being used as
intended ("mostly wrong with a trace of relevant information").

## 8. Efficiency

Agent (from the saved run; RAG and Episodic ran in parallel on different GPUs, so absolute times
are only approximately comparable):

| Metric | RAG | Episodic |
|---|---|---|
| Ingest write ms/chunk (median / p95) | 35.5 / 36.8 | 60.8 / 86.2 |
| Retrieval ms (median / p95) | 14.0 / 15.3 | 14.1 / 15.3 |
| Generation ms (median / p95) | 10,148 / 36,774 | 10,949 / 30,403 |
| Query total ms (median) | 16,790 | 18,112 |
| Prompt tokens (mean; 6k / 32k) | 15,555 (7,651 / 23,460) | 14,105 (7,722 / 20,487) |
| Completion tokens (mean) | 8.2 | 7.3 |
| Memories per session (mean) | 5.5 | 5.5 |
| Reflections | 0 | 0 |

Judge: answer prompt ~1.1k tokens; median call 4.65 s (RAG) / 4.58 s (Episodic), mean 4.34/4.35 s,
max 6.28/6.51 s. 737 model calls across two T4s; `run_info` one-shard elapsed 1,821.7 s
(about 30 min wall). No parse failures, no truncation.

Retrieval diversity and Episodic importance:

- RAG retrieves a different 32k set for almost every question: distinct sets 44 (sh) / 53 (mh),
  distinct rank-ordered sequences 99/99, mean Jaccard 0.46.
- Episodic is more repetitive: distinct sets 10/9, sequences 71/76, Jaccard 0.72.
- At 6k both retrieve one set (1 distinct set, 2 orderings, Jaccard 1.00), so 6k isolates the
  reader.
- Episodic importance: mean 6.55, sd 0.78 (n=22 chunks), rule `heuristic_v1`; target-chunk
  importance 6.35 vs other chunks 6.63 per question (no positive importance signal). RAG gold-chunk
  cosine score 0.50 (n=342).
- Episodic target-fact retrieval 0.78 vs RAG 0.81 (single-hop, pooled).

## 9. Serial-number rule violations

Four rows (2 questions × 2 strategies), all in `mab_fc_sh_32k_r5`:

- q0008: gold fact serial **707**, parsed older value `washington dc` (serial **1929** > 707).
- q0009: gold fact serial **1291**, parsed older value `watertown` (serial **2016** > 1291).

These are genuine data/parse issues: the gold fact serial is not the largest among conflicting facts,
so the benchmark's "largest serial wins" rule is violated for these two questions. The judge's
answers are consistent with the gold (RAG q0008 London = 5; Episodic q0009 Rome = 5; Episodic q0008
abstained = 0; RAG q0009 empty = 0), but the deterministic conflict derivation flags the rule.
Report, do not "fix" the run.

## 10. Caveats

- **Two independent contexts only.** The 6k sh/mh sessions share one fact list; the 32k sh/mh share
  another. Pooled intervals treat questions as independent and are optimistic. Per-session results
  and the same-direction check carry the weight. No cluster bootstrap over contexts is possible.
- **Answer-only run.** The context call was not run; `ctx_score`/`ctx_class` are absent. Context
  evidence is deterministic (`gold_in_context` / `target_fact_retrieved` / `stale_in_context`). Do
  not compare this to the LoCoMo/AdaMem judged context scores.
- **Context judge limitation.** The sample showed the 26k context prompt (7.9k tokens) exceeds the
  model's 4096 tokenizer maximum; the context call was unreliable (76/81 zeros with
  `gold_in_context=True`). The full 26k context is an open limitation for this judge model.
- **Small 8B 4-bit judge, no human calibration in this report.** The judge uses 0/1/5 only, matches
  substring on 99%, and has a handful of clear errors (q0032 false positive; q0081/q0090 false
  negatives). Calibration tooling exists; label the proposed sample before using the judge as a
  primary metric.
- **Single seed, pilot scale.** 4 sessions, 100 questions each, seed 1337. This is not leaderboard
  evidence and is not comparable to published MemoryAgentBench numbers.
- **Multi-hop is near the floor** (1–3% correct). Differences there are not meaningful.
- **6k retrieval is trivial** (all chunks returned, target 100%), so 6k differences reflect the
  reader and ordering only.
- **Episodic importance is `heuristic_v1`** and there are no reflections; the result reflects that
  implementation, not a tuned Episodic agent.
- **MEM1 was not run**, so no three-way comparison is available.
