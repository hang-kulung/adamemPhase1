# LoCoMo Judge Report: RAG vs Episodic (judge prompts v3)

Source: `judge_output/locomo_judge_selene-1-mini-llama-3.1-8b_locomo_judge_prompts_v3/` (`items.jsonl`, `run_info.json`).
All numbers are computed from `items.jsonl`; they are real-model results (not mock).

## 1. Setup

| Item | Value |
|---|---|
| Judge model | `AtlaAI/Selene-1-Mini-Llama-3.1-8B`, rev `427792f1`, 4-bit, Tesla T4 |
| Judge prompts / cutoffs | `locomo_judge_prompts_v3` / `locomo_judge_cutoffs_v1` (correct >= 4, partial >= 2; context answerable >= 4) |
| Agent under judgment | Qwen2.5-7B base, 4-bit, temperature 0, BGE-small-en-v1.5 embeddings (from the saved run `config.json`) |
| Strategies | Flat RAG, Episodic+Reflection (MEM1 was not judged) |
| Data | 213 single-session LoCoMo windows, seed 1337 only, categories 1-4 |
| Items | 2222 = 1111 per strategy, fully paired by question |
| Judge calls | answer score and retrieved-context score per item; 1 context parse failure (RAG `conv-49_s24 q0148`), 5 answer and 2 context outputs recovered by regex |
| Abstentions | answers like "Not mentioned" are skipped by the answer judge: RAG 84 (7.6%), Episodic 111 (10.0%) |

Abstentions are counted as incorrect (score 0) in the "all items" numbers below.

## 2. Headline results (all 1111 questions per strategy)

| Metric | RAG | Episodic | Difference (RAG - Epi) |
|---|---|---|---|
| Judge answer correct (score >= 4) | 64.4% (716) | 51.8% (575) | +12.7 pp, bootstrap 95% CI [9.5, 15.8] |
| Judge mean score (0-5, abstain = 0) | 3.38 | 2.76 | +0.63, 95% CI [0.50, 0.76] |
| Judge mean score, judged only | 3.66 | 3.06 | |
| Strict token-F1 (mean) | 0.386 | 0.323 | +0.063 |
| Strict success rate | 36.4% | 28.8% | +7.6 pp |
| Retrieved context answerable (score >= 4) | 88.1% | 75.0% | |
| Context not answerable (score < 2) | 7.4% | 15.8% | |

Paired comparison (same question, same window, same seed):
- Both correct 481, RAG only 235, Episodic only 94, neither 301.
- By judge score: RAG higher 312, Episodic higher 154, tie 645 (details in section 2a).
- By strict F1: RAG higher 347, Episodic higher 250, tie 514.

RAG beats Episodic on every metric. The bootstrap intervals resample questions independently, so they ignore clustering within the 213 windows and are somewhat too narrow.

## 2a. Per-item win/loss/tie on the judge answer score

Each of the 1111 questions is compared between the two strategies on the 0-5 judge answer score (abstentions count as 0). A "win" means a strictly higher score.

| Subset | Items | RAG wins | Episodic wins | Ties | RAG win % | Episodic win % | Tie % |
|---|---|---|---|---|---|---|---|
| **All** | 1111 | 312 | 154 | 645 | 28.1% | 13.9% | 58.1% |
| 1 multi-hop | 12 | 3 | 4 | 5 | 25.0% | 33.3% | 41.7% |
| 2 temporal | 276 | 91 | 22 | 163 | 33.0% | 8.0% | 59.1% |
| 3 open-domain | 56 | 5 | 5 | 46 | 8.9% | 8.9% | 82.1% |
| 4 single-hop | 767 | 213 | 123 | 431 | 27.8% | 16.0% | 56.2% |

The category rows add up to the totals (3+91+5+213 = 312, 4+22+5+123 = 154, 5+163+46+431 = 645).

- RAG wins about twice as many items as Episodic overall (312 vs 154), about 2.0x in single-hop and 4.1x in temporal (91 vs 22).
- Most items tie (58.1%). Of the 645 ties, 398 are both 5, 190 are both 0 (typically both abstain or both wrong), and 57 are at another score.
- Open-domain is almost all ties (46 of 56) with 5 wins each; multi-hop is 3 vs 4 with 5 ties. Both samples are too small to conclude anything.
- Excluding the 157 pairs in which at least one strategy abstained (954 items remain), RAG wins 253, Episodic wins 133, ties 568. The direction and ratio are about the same (1.9x).

## 3. By category

Category ids follow `benchmarks/locomo.py`: 1 multi-hop, 2 temporal, 3 open-domain, 4 single-hop. Windows are single sessions, so most multi-hop questions were removed upstream.

| Cat | n | RAG correct | Epi correct | RAG strict F1 | Epi strict F1 | RAG ctx answerable | Epi ctx answerable |
|---|---|---|---|---|---|---|---|
| 1 multi-hop | 12 | 50.0% | 33.3% | 0.214 | 0.324 | 75.0% | 58.3% |
| 2 temporal | 276 | 58.7% | 35.5% | 0.156 | 0.151 | 88.4% | 71.7% |
| 3 open-domain | 56 | 41.1% | 37.5% | 0.290 | 0.308 | 60.7% | 53.6% |
| 4 single-hop | 767 | 68.4% | 58.9% | 0.478 | 0.385 | 90.1% | 78.0% |

- The largest gap is temporal (+23 pp judge-correct), where Episodic is much weaker.
- Categories 1 and 3 have very small samples (12 and 56). Treat their rows as indicative only.
- Temporal strict F1 is very low for both (~0.15) while judge-correct is 36-59%, because answers such as "yesterday" or "last year" are right relative to the session date but fail token matching.

## 4. Where the failures come from

Judge answer outcome against the retrieved-context judgment (judged items only):

| Strategy | Context | n | Correct | Partial | Incorrect | Correct rate |
|---|---|---|---|---|---|---|
| RAG | answerable | 929 | 694 | 85 | 150 | 74.7% |
| RAG | partial | 39 | 11 | 6 | 22 | 28.2% |
| RAG | not answerable | 58 | 10 | 9 | 39 | 17.2% |
| Episodic | answerable | 792 | 534 | 72 | 186 | 67.4% |
| Episodic | partial | 81 | 18 | 16 | 47 | 22.2% |
| Episodic | not answerable | 127 | 23 | 15 | 89 | 18.1% |

- Retrieval failures (context not answerable): RAG 58, Episodic 127. Episodic's retrieval is clearly worse.
- Generation failures (context answerable but answer incorrect): RAG 150, Episodic 186. The 7B model fails to use good context in a sizable share of cases for both.
- Context quality predicts answer quality: correct rate falls from ~67-75% with answerable context to ~17-18% without it.
- Abstentions are not only retrieval misses. In 49 of 84 RAG abstentions and 41 of 111 Episodic abstentions the context was judged answerable.
- Sampled generation failures include a city given instead of a country, and a verbose, essentially correct answer judged incorrect.

## 5. Strict F1 versus the judge

- Judged items where strict match failed but the judge scored correct: 604 (RAG 332 of 1027, Episodic 272 of 1000).
- Items where strict match succeeded but the judge scored incorrect: only 14.
- Strict token-F1 therefore under-credits both strategies heavily, and the judge is much more lenient. The ranking (RAG > Episodic) is the same under both.

## 6. Caveats

- Single seed (1337), pilot-scale windows; this is not leaderboard evidence.
- The judge is a small 4-bit 8B model and has not been calibrated against human labels in this report (calibration tooling exists in `scripts/judge_locomo.py`). Spot checks show judge noise in both directions, for example a verbose correct answer scored incorrect.
- Judge leniency on relative-time answers (temporal) is plausible but unverified.
- Abstention differs between strategies (7.6% vs 10.0%), so "all items" numbers include that difference.
- Episodic uses a constant importance placeholder (see `CLAUDE.md`); this result reflects that implementation, not a tuned version.
- MEM1 was not part of this judge run, so no three-way comparison is available.
