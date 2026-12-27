# Why Episodic Memory Underperforms, and How to Improve It

Date: 2026-12-24, updated 2026-12-26. Sections 1-4 diagnose the **old** Episodic version (commit `e814f85`). Sections 5 and 7 describe **Episodic v2**, which the runners now use.

## 1. Summary in simple words

**You were right: Episodic memory is biased towards recent messages, and that is the biggest problem.** It is not the only one.

Think of Episodic as a person allowed to bring five notes into an exam. RAG picks the five notes that best match the question. Episodic gives each note three marks of nearly equal value:

- Is it **recent**?
- Does it **match the question**?
- Does it look **important**?

So matching the question is worth only a third of the decision. A new note about something else can beat an old note that contains the answer.

### A real example

LoCoMo session `locomo_conv-26_s04`, 18 messages. Question: *"What does Caroline's necklace symbolize?"* (answer: love, faith and strength).

| Rank | Message | Recency | Match | Importance | Total |
|---|---|---|---|---|---|
| **1st** | "Congrats Caroline! Good on you for going after what you really care about." | 1.00 | 0.66 | 0.20 | 0.62 |
| 2nd | "Thanks, Melanie. It really mattered. My own journey..." | 0.82 | 0.34 | 0.67 | 0.61 |
| 3rd | "I'm still figuring out the details..." | 0.71 | 0.08 | 1.00 | 0.60 |
| **17th of 18** | **"This necklace is super special to me - a gift from my grandma..."** | 0.12 | **1.00** | 0.00 | 0.37 |

The message with the answer is the best match of all 18. It still comes 17th because it is old and the scorer thinks it is unimportant. Only five messages reach the model, so the model never sees it. RAG ranks it 1st.

### What should be improved?

| Part | Verdict | Action taken |
|---|---|---|
| **Recency** | Main problem | Weight cut from about a third of the score to 0.5 of 5.5 |
| **Importance rating** | Weak rule-based signal | Replaced by an LLM rating from 1 to 10 |
| **Reflections (summaries)** | They push out real evidence | Written less often: when importance adds up to 75, not every 5 messages |
| **Episode formation** | Real but smaller problem | Unchanged: one message is one memory, as in the paper |

Fix the ranking first. Better importance scores or smarter episodes help little while the best-matching message can still finish 17th.

## 2. Evidence from the judged runs

These are real Qwen2.5-7B runs, one seed (1337), scored by Selene-1-Mini 8B. Sources: `AdaMem Judge Report RAG vs Episodic.md`, `LOCOMO_JUDGE_V3_REPORT.md`, `MAB_JUDGED_ANALYSIS.md`.

| | RAG | Episodic |
|---|---|---|
| AdaMem, judged correct (646 tasks) | 44.7% | 31.7% |
| AdaMem, context contained the answer (596 fact tasks) | 73.7% | 45.3% |
| AdaMem, correct **when** context contained the answer | 54.2% | 56.3% |
| LoCoMo, judged correct (1111 questions) | 64.4% | 51.8% |
| LoCoMo, context contained the answer | 88.1% | 75.0% |
| MAB, judged correct (400 questions) | 16.0% | 16.5% |

On AdaMem, both strategies answer equally well once the right memory is present. Episodic loses because the right memory is missing more often. On LoCoMo missing context is also the larger part, though Episodic is somewhat weaker even with good context (67.4% vs 74.7%).

The AdaMem and LoCoMo reports describe those runs as using constant importance; the MAB run used the heuristic.

## 3. Offline ranking test

I replayed the ranking step and checked whether **all** gold evidence messages were in the top 5. No LLM was used. This isolates ranking from the model's answering ability.

| Ranking | LoCoMo, 1 session (1203 q) | LoCoMo, 5 sessions (1264 q) | AdaMem (596 q) |
|---|---|---|---|
| RAG (match only) | 80.1% | 60.7% | 47.1% |
| Current Episodic, no reflections | 59.2% | 31.3% | 25.0% |
| Current Episodic + stand-in reflections | 50.0% | 29.4% | 22.3% |
| Constant importance, no reflections | 46.5% | 27.8% | 18.6% |
| Recency only | 11.0% | 2.1% | 2.0% |

The gap widens as memory grows: about 21 points with 23 messages on average, 29 points with 107.

### Is it really recency? Hit rate by age of the evidence

| | Oldest third | Middle third | Newest third |
|---|---|---|---|
| LoCoMo 1 session, RAG | 82% | 78% | 80% |
| LoCoMo 1 session, current Episodic | **41%** | 72% | 84% |
| LoCoMo 5 sessions, RAG | 59% | 63% | 62% |
| LoCoMo 5 sessions, current Episodic | **8%** | 32% | 64% |
| AdaMem, RAG | 43% | 48% | 64% |
| AdaMem, current Episodic | **16%** | 27% | 59% |

This is the clearest proof of the bias. Episodic roughly matches RAG on new evidence and collapses on old evidence. The benchmarks mostly ask about older content: only 22% of LoCoMo and 8% of AdaMem evidence lies in the newest third.

### By question type (all evidence in top 5)

| | RAG | Current Episodic |
|---|---|---|
| LoCoMo single-hop (840) | 80% | 62% |
| LoCoMo temporal (293) | 83% | 53% |
| LoCoMo open-domain (58) | 71% | 57% |
| LoCoMo multi-hop (12, too few to interpret) | 67% | 42% |
| AdaMem factual recall (173) | 77% | 52% |
| AdaMem tool/document (122) | 52% | 18% |
| AdaMem knowledge update (147) | 41% | 23% |
| AdaMem multi-step (154) | 15% | 2% |

Temporal and tool/document questions suffer most, matching the judged reports.

## 4. Technical causes, in order of impact

Line numbers refer to `agents/episodic/agent.py` before the change.

### 4.1 Recency: too much weight, and stretched

- Weights default to 0.34 / 0.33 / 0.33 for recency / relevance / importance (line 42). All judged-run configs use the same values.
- Recency is linear in position (line 102), then min-max normalised on every query (lines 106-113). The newest memory always scores 1.0 and the oldest 0.0, whatever the real time gap.
- Line 122 adds the three terms. A brand-new memory therefore starts 0.34 ahead of the oldest one, slightly more than the entire range relevance can contribute (0.33).

Removing recency while keeping relevance and importance equal raises LoCoMo from 59.2% to 73.4% and AdaMem from 25.0% to 35.4%.

### 4.2 Importance: a weak signal with too much weight

AUC is the chance that a gold message is rated above another message; 0.50 is a coin flip.

| | AUC |
|---|---|
| LoCoMo, 1 session | 0.63 |
| LoCoMo, 5 sessions | 0.65 |
| AdaMem | 0.56 |

The heuristic counts numbers, names, commitment phrases, tool output and novelty. It has no knowledge of the question, so it cannot say what will matter later. The necklace message got the lowest rating in its session.

It is still useful in small doses. Weight 0.2 improves on RAG for LoCoMo (82.2% vs 80.1%) but not AdaMem (45.6% vs 47.1%). About 0.1 is a reasonable compromise. Constant importance is worse than the heuristic because it leaves recency as an equal partner to relevance.

### 4.3 Reflections use evidence slots

- A summary of the last five messages is written every five messages (lines 250, 261) and competes for the same five places.
- It is stored with the turn counter **after** that counter has advanced (line 287), so it is stamped newer than its own sources and collects extra recency credit.

With match-only ranking, adding stand-in reflections cuts recall from 80.1% to 74.0% on LoCoMo and from 47.1% to 42.4% on AdaMem. This test is strict: a good real summary may contain the answer, but it gets no credit here.

### 4.4 Episode formation is thin

One message is stored as one "episode". A reply such as "Yes, last Tuesday!" has no meaning without the message before it, yet it is matched alone.

Letting the best adjacent message contribute 20% of the match score gives, relative to RAG:

| LoCoMo, 1 session | LoCoMo, 5 sessions | AdaMem |
|---|---|---|
| +1.8 pp | +3.3 pp | +2.9 pp |

This is what makes Episodic different from RAG: it uses the order of events.

## 5. Episodic v2

Episodic v2 (`agents/episodic_v2/`) is the only version the runners use. The old one is kept unchanged in `agents/episodic/` for reference. V2 is based on Generative Agents (Park et al. 2023, arXiv 2304.03442) and the authors' released code. Call it **"episodic memory with importance-triggered summaries, based on Generative Agents"**, not an exact implementation of the paper.

| | Old | New | Paper | Authors' code |
|---|---|---|---|---|
| Importance | Rules | LLM, 1-10 | LLM, 1-10 | LLM, 1-10 |
| Weights (recency / relevance / importance) | 0.34 / 0.33 / 0.33 | **0.5 / 3 / 2** | 1 / 1 / 1 | 0.5 / 3 / 2 |
| Recency | Linear | 0.99 per memory | 0.995 per game hour | 0.99 per memory |
| Reflection trigger | Every 5 messages | Importance adds up to **75** | 150 | 150 |
| Reflection content | Summary, 1 call | **Summary, 1 call** | 3 questions, search, 5 insights each | Same as paper |
| Reflection importance | Average of sources | Average of sources | LLM | LLM |

**Differences from the paper, and why**

- **Rating prompt:** the paper asks for "poignancy" with examples such as a break-up. Ours asks how important a memory is to remember, with invented examples that suit chats, work conversations, agent logs and fact lists. All benchmarks share one prompt.
- **Summaries instead of questions and insights:** fewer LLM calls, and our questions mostly ask for facts.
- **75 instead of 150:** our sessions are much shorter than the paper's simulated days. The value was not tuned on accuracy.
- **Weights:** the paper's text says equal weights; we use those in the released code. We had seen offline results for both before choosing.
- **Recency direction:** the released code appears to give the highest recency to the *least* recently used memory. We follow the paper, so newer memories score higher.
- **Recency counts from when a memory was stored,** not last retrieved, so one question cannot affect the next.

**LLM calls:** one per new message (a single number) and one per summary. Replies are saved in `outputs/episodic_cache/` and reused for identical input, including by later runs. Report both new and reused calls, because the saving comes from our setup, not from the architecture. Each run prints both.

## 6. Limits of this evidence

- **Recall is not accuracy.** Finding the evidence does not guarantee a correct answer. Only a real 7B run can show that.
- **Different embedder.** The replay used `all-MiniLM-L6-v2` because the project's BGE model is not on this machine. MiniLM also cuts text at 256 tokens, which matters for long documents. Exact numbers will differ with BGE.
- **Stand-in reflections.** Sections 3-4 used the average of the source embeddings and section 7 used the opening words of each message, not text written by the model.
- **No unseen test set.** The weights come from the authors' code, but these offline results were seen before choosing them. LoCoMo has only 10 conversations.
- **MAB and AMA were not replayed**, and the raw 7B run files are not on this machine.
- One seed, pilot scale. This is not leaderboard evidence.

## 7. Offline check of the new version

Run with the real agent code through `scripts/eval_episodic_retrieval.py`. **No LLM was used, so ratings and summaries are stand-ins:** "flat" rates every message 5, "length" rates longer messages higher, and a summary is the opening words of each message. MiniLM embeddings. Share of questions with all gold evidence in the top 5, with the difference from RAG and its 95% cluster-bootstrap interval:

| | LoCoMo, 1 session (1203 questions) | AdaMem (596 questions) |
|---|---|---|
| RAG | 80.1% | 47.1% |
| New, flat ratings | 77.4% (-2.7 [-3.9, -1.8]) | 43.3% (-3.9 [-6.0, -1.7]) |
| New, flat ratings, no summaries | 78.2% (-1.9 [-2.4, -1.4]) | 45.1% (-2.0 [-4.0, -0.2]) |
| New, length ratings | 80.8% (+0.7 [-1.2, +2.8]) | 41.4% (-5.7 [-9.3, -1.9]) |
| New, length ratings, no summaries | 82.0% (+1.8 [-0.3, +4.3]) | 41.8% (-5.4 [-8.9, -1.6]) |

The old version scored 50.5% and 21.3% in the same kind of test, with stand-in summaries and its rule-based ratings.

**What this means**

- Most of the recency problem is gone, but Episodic is still behind RAG on AdaMem in every variant.
- The result depends on the ratings, which have 2 of the 5.5 points. Only Qwen's real ratings can show which way that goes.
- Summaries lower recall by about 0.4-1.8 points here. The test gives no credit for facts inside a summary, so that cost may be overstated.

MEM1 has no retrieval step, so it has no row here.

### Before a full real run

Rate about 200 messages with the real model first. `Qwen/Qwen2.5-7B` is the base model, not Instruct, so check that replies are readable (`rating_ok`), that ratings vary, and how long a call takes.

### Reproduce

```bash
M=sentence-transformers/all-MiniLM-L6-v2
python scripts/eval_episodic_retrieval.py --dataset locomo --window-sessions 1 --embedding-model $M
python scripts/eval_episodic_retrieval.py --dataset adamem --embedding-model $M
```

Omit `--embedding-model` to use the project's BGE model, which will be downloaded if it is not cached.
