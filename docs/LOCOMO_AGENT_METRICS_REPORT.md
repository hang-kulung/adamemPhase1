# LoCoMo Agent Metrics Report: RAG vs Episodic

Run: `full_benchmark_runs/locomo__agents_full__20261201-212801/` (config `configs/phase1_locomo_agents_full.yaml`, status completed, real run, not mock).
Source: all 426 `metrics.json` files (213 windows x 2 strategies, seed 1337, scoring `v2_strict`).

## 1. Setup

| Item | Value |
|---|---|
| Agent model | Qwen2.5-7B base, 4-bit, float16, remote CUDA backend, temperature 0, max 256 new tokens |
| Embeddings | BAAI/bge-small-en-v1.5 |
| Strategies | Flat RAG, Episodic+Reflection (MEM1 not run) |
| Windows | 213 single-session LoCoMo windows, seed 1337 only |
| Scored questions | 1111 per strategy (categories 1-4; no window had zero scored turns) |
| Turns | 5836 per strategy |
| Scoring | `v2_strict` (strict token-F1; temporal questions use date matching); `format_ok_rate` is null (not applicable) |
| Runtime | RAG about 74 min, Episodic about 2.2x longer (see section 5) |

Numbers below are weighted by scored questions (pooled over windows) unless stated. Macro averages over windows differ by under 1 pp.

Metric meanings (from `evaluator/locomo_metrics.py`):
- `task_success_rate`: strict success. Non-temporal: token-F1 >= 0.5. Temporal gold dates: exact date match.
- `answer_accuracy`: mean strict token-F1 (0 when the answer is an abstention).
- `success_lenient_rate`: the older, more lenient verdict, kept so inflation stays visible.
- `content_hit_rate`: gold content present in the answer regardless of verbosity (date anchor for temporal).
- `retrieval_recall_mean`: mean evidence recall of the retrieved memories.
- `abstain_rate`: fraction of answers that say "not mentioned / no information".

## 2. Headline comparison

| Metric | RAG | Episodic | RAG - Epi | Window-level 95% CI (bootstrap) |
|---|---|---|---|---|
| Strict success rate | 36.4% | 28.8% | +7.6 pp | [4.9, 10.3] |
| Answer accuracy (mean F1) | 0.386 | 0.323 | +0.063 | [0.041, 0.086] |
| Lenient success rate | 37.0% | 30.1% | +6.9 pp | [4.1, 9.7] |
| Content-hit rate | 42.8% | 36.1% | +6.8 pp | not computed |
| Retrieval recall (mean) | 0.841 | 0.766 | +0.074 | [0.040, 0.108] |
| Abstain rate | 7.6% | 10.0% | -2.4 pp | [-4.4, -0.5] |
| Mean answer length (tokens) | 7.1 | 8.2 | | |

Per window (windows where a strategy is strictly ahead / tie / behind):
- Answer accuracy: RAG ahead in 130, Episodic ahead in 71, tie in 12.
- Strict success: RAG ahead in 91, Episodic ahead in 39, tie in 83.
- Retrieval recall: RAG ahead in 78, Episodic ahead in 49, tie in 86.
- Abstention: Episodic abstains more in 44 windows, RAG in 26, tie in 143.

The bootstrap resamples windows, so the intervals account for clustering within windows. They exclude zero for all five metrics.

## 3. By category (pooled, strict)

| Category | n | RAG success | Epi success | RAG mean F1 | Epi mean F1 |
|---|---|---|---|---|---|
| single-hop | 767 | 47.7% | 36.8% | 0.478 | 0.385 |
| temporal | 276 | 8.0% | 6.9% | 0.156 | 0.151 |
| open-domain | 56 | 26.8% | 30.4% | 0.290 | 0.308 |
| multi-hop | 12 | 8.3% | 16.7% | 0.214 | 0.324 |

- Single-hop drives the overall gap: RAG is +10.9 pp. It is 69% of the questions.
- Temporal is very low for both under strict date matching and shows no real difference (8.0% vs 6.9%).
- Open-domain (56) and multi-hop (12) slightly favor Episodic, but the samples are too small to conclude anything. Multi-hop is mostly removed by single-session windows.

## 4. Retrieval

- RAG retrieves evidence better: recall 0.841 vs 0.766. Episodic had recall 1.0 in 84 windows and RAG in 93; Episodic had one window with recall 0.
- The retrieval gap matches the answer gap: the higher-recall strategy also answers more questions correctly. This does not by itself prove retrieval is the only cause (see the judge report for a generation-failure breakdown).
- Episodic stores episodes plus reflections, so each query has more candidates to rank; its retrieved set contains the needed evidence less often. The importance score is a constant placeholder, so ranking gets no help from importance.

## 5. Cost

| | RAG | Episodic |
|---|---|---|
| Memory writes (total) | 4725 | 5584 |
| Writes per window | 22.2 | 26.2 |
| Mean time per window | 19.8 s | 42.9 s |
| Mean time per turn | 738 ms | 1574 ms |
| Total compute time | 1.17 h | 2.54 h |

- Episodic writes 859 more memories, which correspond to the reflections.
- Episodic takes 2.16x the total time (reflection generation) and is also the less accurate strategy in this run, so it has worse accuracy at higher cost here.
- Timings come from a remote GPU backend and include both writes and answers.

## 6. Interpretation

1. RAG is consistently better than Episodic on this pilot subset: higher strict success, F1, recall, and lower abstention. The result holds window by window (RAG ahead in about 2x as many windows as Episodic).
2. The gain is concentrated in single-hop questions. For temporal questions both are poor under strict scoring, and there is no meaningful difference.
3. Episodic's reflections add cost without improving retrieval or accuracy here. This reflects the current implementation (constant importance, per-query normalization), not the idea in general.
4. Both abstain at a noticeable rate (7.6% and 10.0%), which caps the achievable score.

## 7. Consistency with the judge report

The strict numbers here match the judge items exactly (strict success 36.4% / 28.8%, mean F1 0.386 / 0.323). The judge-based comparison in `docs/LOCOMO_JUDGE_V3_REPORT.md` shows the same ordering with a larger gap (64.4% vs 51.8% judged correct), because strict matching under-credits answers like relative dates and verbose correct answers.

## 8. Caveats

- One seed, one 7B 4-bit model, pilot scale; this is not leaderboard evidence.
- Strict scoring under-credits temporal and verbose answers; the judged numbers are less harsh.
- `run_info.json` lists only `episodic` in its top-level `strategies` field, but both strategy runs report `completed` with 0 failed runs, and all 426 `metrics.json` files are present.
- No MEM1 comparison is included.
