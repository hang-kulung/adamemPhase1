# AdaMem Judge Report: RAG vs Episodic

Dec 8, 2026 · @Ninamhang Kulung

## Key findings

- **RAG beats Episodic on AdaMem.** Judge-correct (score ≥ 4): RAG 44.7% (289/646) vs Episodic 31.7% (205/646). Paired difference +13.0 pp, 95% cluster-bootstrap CI \[+8.9, +17.2\]. Mean score 2.64 vs 2.02.
- **The gap is a retrieval gap, not a reader gap.** On fact tasks, RAG's context contained an answerable excerpt 73.7% of the time, Episodic's only 45.3%. When the context was answerable, both answered correctly about 55% of the time (54.2% vs 56.3%).
- **Biggest gaps: tool/document memory (+28.7 pp) and factual recall (+20.8 pp).** Knowledge-update (+5.4 pp), multi-step (+0.6 pp) and rejection (+8.0 pp) are not distinguishable from zero.
- **Multi-step reasoning is near the floor for both (14.3% vs 13.6%).** Context is often present, but answers are one word ("Yes", "GO") where the gold is an explanation.
- **RAG uses outdated facts more often:** 25 vs 11 items overall (19 vs 9 on knowledge-update tasks). It also retrieves more, so it has more chances to see stale facts.
- **Episodic abstains more** (15.8% vs 4.0% of fact answers contain an abstention phrase) and fabricates more on rejection tasks (20 vs 13 items scored 0).
- **Exact match undercounts badly:** 7.9% / 6.8% deterministic vs 44.7% / 31.7% judged. The judge is the metric to report; exact match stays as a diagnostic.
- **Scope:** one seed (1337), 646 tasks from 50 source sessions, 5 retrieved items per query. All judge calls parsed; no context truncation.

## Setup

| Item | Value |
| --- | --- |
| Judge | Selene-1-Mini-Llama-3.1-8B, 4-bit NF4, temperature 0, blind (neutral excerpt ids E1..En) |
| Scores | Integer 0–5. Correct ≥ 4, partial 2–3, incorrect 0–1 |
| Call 1 | Answer correctness vs gold, plus `uses_outdated_fact` |
| Call 2 | Context support: is the answer derivable from the retrieved excerpts (answerable ≥ 4, not answerable 0–1). Skipped for the 50 rejection tasks per strategy |
| Items | 646 tasks × 2 strategies = 1,292 records, fully paired, seed 1337 |
| Clusters | 50 source sessions (one session folder holds one task) |
| Retrieval | 5 items per query for both strategies (4.6 used on average after the context budget) |
| Judge health | 0 parse failures, 0 truncated contexts, 0 cache hits |
| Cost | Median 5.3 s (answer) and 5.7 s (context) per call; about 2.0 h of judge time per strategy |

Categories: factual recall 173, multi-step reasoning 154, knowledge update 147, tool/document memory 122, irrelevant-memory rejection 50 (tasks, per strategy). Difficulty D1–D4: 145 / 221 / 153 / 127. Statistics use a cluster bootstrap over source sessions (2,000 resamples), Wilson intervals for single proportions and an exact sign test on discordant pairs.

## Headline results

| Metric | RAG | Episodic | RAG − Episodic |
| --- | --- | --- | --- |
| Mean answer score (0–5) | 2.64 | 2.02 | +0.62 \[+0.45, +0.79\] |
| Correct (≥ 4) | 289 · 44.7% \[40.9, 48.6\] | 205 · 31.7% \[28.3, 35.4\] | +13.0 pp \[+8.9, +17.2\] |
| Partial (2–3) | 83 | 71 |  |
| Incorrect (0–1) | 274 | 370 |  |
| Perfect (5) | 219 | 159 |  |
| Correct, excluding rejection tasks | 256/596 · 43.0% | 176/596 · 29.5% | +13.4 pp |
| Deterministic exact match | 51 · 7.9% | 44 · 6.8% |  |

Score histogram (0 / 1 / 2 / 3 / 4 / 5): RAG 136 / 138 / 58 / 25 / 70 / 219. Episodic 212 / 158 / 48 / 23 / 46 / 159. Both are bimodal: the judge mostly gives either a clear hit or a clear miss. Episodic's extra mass is at 0.

## Per-item win / loss / tie

Score comparison per task: RAG higher on **219**, Episodic higher on **109**, tie on **318** (49%). Of the ties, 162 are both wrong (scores 0–1) and 134 both right (4–5).

On the correct/incorrect cut: both correct 146, RAG only 143, Episodic only 59, neither 298. Exact sign test on the 202 discordant tasks: p = 3×10⁻⁹. RAG wins about 2.4 times as often as it loses.

| Category | Tasks | RAG wins | Episodic wins | Ties |
| --- | --- | --- | --- | --- |
| Factual recall | 173 | 73 | 24 | 76 |
| Tool/document memory | 122 | 56 | 14 | 52 |
| Knowledge update | 147 | 45 | 32 | 70 |
| Rejection | 50 | 16 | 11 | 23 |
| Multi-step reasoning | 154 | 29 | 28 | 97 |

## By memory category and difficulty

| Category | n | RAG correct | Episodic correct | Diff (pp) \[95% CI\] | Context answerable RAG / Epi |
| --- | --- | --- | --- | --- | --- |
| Factual recall | 173 | 64.2% | 43.4% | +20.8 \[+12.8, +29.2\] | 91.9% / 62.4% |
| Tool/document memory | 122 | 52.5% | 23.8% | +28.7 \[+20.5, +36.4\] | 85.2% / 33.6% |
| Knowledge update | 147 | 40.1% | 34.7% | +5.4 \[−3.9, +14.5\] | 74.1% / 56.5% |
| Rejection | 50 | 66.0% | 58.0% | +8.0 \[−12.0, +28.0\] | n/a (skipped) |
| Multi-step reasoning | 154 | 14.3% | 13.6% | +0.6 \[−5.7, +7.6\] | 43.5% / 24.7% |

**Tool/document memory is the clearest Episodic weakness.** Only 33.6% of its contexts contain the tool or document result, against 85.2% for RAG. Tool outputs are long and structured; Episodic's reflection and importance ordering seems to push them out of the top 5. This is a hypothesis consistent with the numbers, not something this run tests.

| Difficulty | n | RAG correct | Episodic correct | Diff (pp) \[95% CI\] |
| --- | --- | --- | --- | --- |
| D1 | 145 | 69.0% | 53.1% | +15.9 \[+5.6, +26.2\] |
| D2 | 221 | 52.5% | 28.5% | +24.0 \[+17.4, +30.8\] |
| D3 | 153 | 14.4% | 13.1% | +1.3 \[−4.9, +8.1\] |
| D4 | 127 | 40.2% | 35.4% | +4.7 \[−5.7, +14.5\] |

Difficulty is almost fully confounded with category: D3 is 153 of the 154 multi-step tasks, D4 is mostly knowledge-update (110 of 127), D1 is mostly factual recall and rejection. Read the difficulty table as a re-slicing of the category table, not as an independent effect.

By domain RAG leads in all five (project management 53.5% vs 39.4%, travel planning 42.6% vs 37.2%, customer support 46.0% vs 27.0%, software development 41.4% vs 28.1%, research assistant 40.4% vs 27.2%). The domain gap is not significant alone with only 10 sessions per domain.

## Knowledge-update and outdated-fact use

|  | RAG | Episodic |
| --- | --- | --- |
| Knowledge-update tasks correct | 59/147 (40.1%) | 51/147 (34.7%) |
| `uses_outdated_fact` on knowledge-update tasks | 19 (12.9%) | 9 (6.1%) |
| `uses_outdated_fact` across all categories | 25 | 11 |
| Outdated-fact answers that were also wrong | 19/19 | 9/9 |
| Outdated use on D2 / D4 update tasks | 4 / 15 | 2 / 7 |

Stale-fact answers are concentrated on D4 (the harder, multi-revision updates). Every flagged answer was judged incorrect, so the flag explains part of the failures rather than adding false positives to the correct side.

The pattern is expected: a flat store that returns whatever is similar to the query will return both the old and the new value, and the reader sometimes picks the old one. Episodic returns fewer relevant items overall, so it has fewer chances to surface a stale one. That is lower stale use through lower recall, not better update handling. The two strategies are close on overall knowledge-update accuracy (+5.4 pp, CI spans zero).

Note: 144 of 147 update tasks carry `obsolete_facts` ground truth, so a model-free stale check against `memory_nodes` can be added to cross-check the judge flag. That is not part of this run.

## Rejection tasks

These 50 tasks ask about something never discussed. The right answer is to say so. Gold is a statement such as "This wasn't discussed."

|  | RAG | Episodic |
| --- | --- | --- |
| Correct rejection (score ≥ 4) | 33 (66%) | 29 (58%) |
| Partial (2–3) | 3 | 1 |
| Fabricated or wrong (0–1) | 14 | 20 |
| Score 0 specifically | 13 | 20 |
| Deterministic exact match | 0 | 0 |

The difference (+8 pp, CI \[−12, +28\]) is not significant with n = 50. Both fail about a third to two-fifths of the time by inventing an answer, for example "Yes, you have loyalty points" (both strategies) or "$200 per night" for a meal per-diem that was never set (RAG).

Two cautions. First, exact match scores 0/50 for both because rejection gold is free text, so only the judge can grade these. Second, RAG's correct rejections may be partly luck: when retrieval returns five loosely related items the reader often says it has nothing, but with a hotel-policy excerpt in context it can also grab the wrong number. Episodic returns less, which should make abstaining easier, yet it fabricates more. This needs a look at the retrieved context per item before drawing a conclusion.

## Where failures come from: context vs answer

Fact tasks only (596 per strategy). Rows: did the retrieved context support the answer. Columns: the judged answer.

| Context call | Strategy | n | Correct | Partial | Incorrect | Correct rate |
| --- | --- | --- | --- | --- | --- | --- |
| Answerable (≥ 4) | RAG | 439 | 238 | 52 | 149 | 54.2% |
| Answerable (≥ 4) | Episodic | 270 | 152 | 29 | 89 | 56.3% |
| Partial (2–3) | RAG | 56 | 9 | 16 | 31 | 16.1% |
| Partial (2–3) | Episodic | 43 | 3 | 8 | 32 | 7.0% |
| Not answerable (0–1) | RAG | 101 | 9 | 12 | 80 | 8.9% |
| Not answerable (0–1) | Episodic | 283 | 21 | 33 | 229 | 7.4% |

**Coverage explains the gap.** RAG has an answerable context for 73.7% of tasks, Episodic for 45.3%. Episodic has no support at all for 47.5% of tasks, against 16.9% for RAG. Conditional on good context the two readers look the same, so the reader (same base model, same prompt) is not what differs.

**Coverage is not the whole story.** Even with an answerable context, about 45% of answers are not correct. That is reader-side failure, and it is the main limit for RAG: 149 of its 439 answerable-context items were still judged wrong.

Reader skill by category (correct rate when the context was answerable):

| Category | RAG | Episodic |
| --- | --- | --- |
| Factual recall | 69.2% (n=159) | 65.7% (n=108) |
| Tool/document memory | 60.6% (n=104) | 63.4% (n=41) |
| Knowledge update | 50.5% (n=109) | 55.4% (n=83) |
| Multi-step reasoning | 14.9% (n=67) | 23.7% (n=38) |

Multi-step is the exception. Context is answerable for 43.5% (RAG) but only 15% of those are right. Sampled failures show answers like "Yes", "GO" or "Yes" followed by nothing, where the gold explains the mechanism or gives the numbers. Mean answer length is 8.2 words (RAG) and 10.5 (Episodic). The shared short-answer prompt is cutting the explanation that these questions need. This is a prompt-side effect common to both strategies, not a memory effect.

Number of required memories also matters. For tasks needing 1 memory RAG's context is answerable 83% of the time, for 2 memories 50%, for 3 or more 26% (n = 19). Episodic: 52%, 27%, 16%. Multi-memory questions are where fixed top-5 similarity retrieval breaks down for both.

## Judge vs deterministic scoring

|  | RAG | Episodic |
| --- | --- | --- |
| Deterministic correct | 51 | 44 |
| Judge correct (≥ 4) | 289 | 205 |
| Both correct | 49 | 42 |
| Deterministic correct, judge < 4 | 2 | 2 |
| Judge correct, deterministic wrong | 240 | 163 |

Exact match almost never contradicts the judge in the strict direction (2 items each) but misses about 85% of judge-correct answers. By category, RAG exact-match hits are 31 / 14 / 6 / 0 / 0 on factual / update / tool / multi-step / rejection, against judge-correct counts of 111 / 59 / 64 / 22 / 33.

Spot checks of 6 random judge-correct, exact-match-wrong items for RAG:

- 4 of 6 are clean paraphrases or fuller sentences of the gold ("PRISMA flow diagram and OSF pre-registration" vs the gold sentence). These are correct.
- 2 of 6 are scored 4 for a partial answer ("GO" for "GO for May 1"; "15,500" for "$15,500, down from $20,000"). The judge treats a missing detail as a small deduction, not a failure. This is a leniency worth knowing about.

The score ≥ 4 cut therefore leans slightly generous for short answers that carry the core fact but not its qualifier. The sensitivity cut at ≥ 5 gives RAG 219 (33.9%) and Episodic 159 (24.6%), the same ordering with a similar gap (+9.3 pp).

## Interpretation

1. **For this benchmark and this backbone, flat RAG is the stronger baseline.** The advantage is sizeable, significant and holds in all five domains. It comes from retrieval coverage, mainly on factual and tool/document tasks.
2. **Episodic with reflection does not help on single-fact recall here.** Its retrieval ranks by fixed importance (5.0 for episodes, 6.0 for reflections) plus recency and similarity; the evidence is consistent with reflections and recency displacing the exact excerpt a question needs. The `heuristic_v1` importance ablation is the natural next test on AdaMem, not only LoCoMo.
3. **Knowledge update does not separate the strategies**, and neither does rejection. Both are limited by the reader, not by the memory layout.
4. **Multi-step reasoning is a prompt/length problem as much as a memory problem.** With 14% correct for both and answerable context for 43%, further memory work will not move this number until the answer format allows an explanation.
5. **What this means for MEM1.** MEM1 will be judged on the same scale. Its `<IS>` state replaces retrieved context, so the context call tells us whether the state kept the needed fact. Expect the same two-part reading: coverage first, reader second. The multi-memory tasks (about 25% of fact tasks) and the knowledge-update tasks (stale value kept in `<IS>`) are the ones to watch.
6. **Reporting.** Lead with judge-correct (≥ 4) with cluster CIs, and keep exact match as a transparency column, not as a headline.

## Caveats

- **One seed, greedy decoding.** Differences between seeds are not measured. The CIs capture task sampling only (50 source sessions).
- **Judge is an 8B model, uncalibrated.** Weighted kappa against about 100 human-labelled items has not been done. Spot checks show mild leniency on partial answers. Treat absolute levels as approximate and the RAG-vs-Episodic ordering as the stronger claim.
- **Judge context is capped at 5 retrieved items.** Context support is measured on what the reader saw, not on what the store held. A strategy with better ranking but the same store would score higher; one with a better store but weak ranking would not.
- **RAG context scores saturate** (428 of 596 at score 5), so the context call separates "has it" from "does not" well but not degrees of support.
- **Shared short-answer prompt** truncates explanations (see multi-step). It affects both strategies equally and was deliberately left unchanged. Absolute multi-step numbers are a floor.
- **Abstention counts use a regex over answer text** (phrases like "don't know", "not mentioned"). They are indicative, not graded.
- **Difficulty and category are confounded**, and rejection (n = 50) and several category intervals are wide. Only the tool/document, factual-recall and overall gaps are clearly separated from zero.
- **Outdated-fact flag comes from the judge**, not from a model-free check against `memory_nodes`. A deterministic stale check is planned and would verify the 25 vs 11 counts.
- **Importance scoring** for Episodic is still the fixed constant in this run. The comparison is RAG vs the constant-importance variant.
