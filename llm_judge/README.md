# llm_judge: offline Claude Haiku judge for saved runs

Scores saved benchmark runs (RAG, Episodic, MEM1) with an LLM judge. Run folders are only read;
results go to `outputs/judge/`. Ported from the Selene-8B judge bundles in
`../benchmarks_bundles/*/evaluator/{locomo,adamem,mab}_judge.py`: same items, prompts, score
scale, cutoffs and record format (`items.jsonl`, `run_info.json`); the judge model is now Claude
Haiku 5.5 (`claude-haiku-5-5`), with three interchangeable backends.

| benchmark | calls | prompt set (default) | score |
|---|---|---|---|
| `locomo` | answer + ctx | `v3` = locomo_answer_v2 + locomo_context_v3 + fewshot_v3 | 0-5; correct ≥4, partial ≥2 |
| `adamem` | answer (+ `uses_outdated_fact`) + ctx (none for `irrelevant_memory_rejection`) | `v4` = adamem_answer_v1 + context_v2 + fewshot_v4 | 0-5 |
| `mab` | answer (+ `uses_outdated_fact`, outdated values from `mab_diagnostics`) + ctx | `v1` | 0-5 |
| `ama` | answer only | `v2` = ama_answer_v2 + ama_fewshot_v2 (graded, with reason); `v1` = upstream yes/no prompt (`evaluator/ama_judge.py`) | v2: 0-5, correct ≥4; v1: 1/0 |

The judge never sees strategy names, memory ids, session or episode ids: excerpts are aliased
E1..En and mapped back in `ctx_supporting_ids`. Abstentions: LoCoMo/MAB skip the answer call
(score 0); AdaMem judges them (rejection tasks expect one). Cutoffs and limits:
`configs/<benchmark>_judge_haiku_v1.yaml`, AMA v2 `configs/ama_judge_haiku_v2.yaml` (same class cutoffs as the bundle; context budget
raised to 32k tokens, 48k for MAB, because Haiku has a 1M context, so excerpts are not dropped).

## Prompt layout

Each bundle prompt is `instructions + examples + "## Case to grade/rate" + case`. It is split at
the last case marker into a **system** part (identical for every case of a call type) and the
**case** (user message); `system + "\n\n" + case` is the bundle prompt byte for byte
(`core.split_prompt`). The system part is prompt-cached by the API and the CLI, and is one file
per handoff batch.

## Backends

All backends fill one cache (`<out dir>/cache.jsonl`, keyed by judge model + prompt hashes +
case, not by backend), so a run can be started with one backend and finished with another.
Each cache record keeps `backend`, the reported `model` and `usage`; failed parses are never
cached and are asked again (one immediate retry with a "return only the JSON" suffix).

- **`claude_cli`** (default): `claude -p --model haiku --system-prompt <system> --tools ""
  --strict-mcp-config --no-session-persistence --setting-sources "" --output-format json --effort
  medium`, case on stdin, from an empty directory (`~/.cache/llm_judge_cli_cwd`), `--workers`
  calls in parallel. Uses the Claude Code sign-in (subscription), no API key. Stops cleanly on a
  usage limit (exit 2); rerun later to continue.
- **`api`**: Anthropic Messages API via the `anthropic` SDK (`pip install anthropic`; then
  `ant auth login` or set `ANTHROPIC_API_KEY`). System part sent with `cache_control`,
  `output_config.effort`, `max_tokens` from the config (thinking included).
- **`handoff`**: for Claude Code subagents (model haiku). The run writes the uncached requests
  to `<out dir>/handoff/batches/<call>_<system id>_<n>.jsonl` (lines `{key, call, system, case}`)
  with the instructions in `handoff/systems/<system id>.md` and a `handoff/README.md`, and exits
  with code 3. Each subagent answers one batch into `handoff/results/<batch>.jsonl` (lines
  `{key, output}`). Rerunning the same command imports the results (moved to
  `results/imported/`), re-exports anything missing or unparseable, and writes `items.jsonl`
  once nothing is pending.
- **`mock`**: deterministic stand-ins for plumbing tests.

## Usage

```bash
R1=outputs/adamem__agents_full__20261201-212801   # RAG + Episodic
R2=outputs/adamem__agents_full__20261212-100930   # MEM1
python -m llm_judge run adamem --root $R1 --root $R2 --dry-run          # counts and prompt sizes
python -m llm_judge run adamem --root $R1 --root $R2 --sample 20        # pilot -> items.sample20.jsonl
python -m llm_judge run adamem --root $R1 --root $R2 --workers 6        # full -> items.jsonl
python -m llm_judge run adamem --root $R1 --root $R2 --backend api      # same, through the API

# subagent handoff
python -m llm_judge run locomo --root ... --backend handoff             # exit 3: batches written
python -m llm_judge agent-prompts --dir outputs/judge/locomo_judge_claude-haiku-5-5_v3   # one prompt per batch
#   ... start one haiku subagent per prompt ...
python -m llm_judge run locomo --root ... --backend handoff             # import, then items.jsonl
python -m llm_judge status --dir outputs/judge/locomo_judge_claude-haiku-5-5_v3
```

Options: `--strategies` (default `rag episodic mem1`), `--calls both|answer|ctx`, `--prompts`
(older bundle sets), `--cutoffs`, `--effort low|medium|high`, `--limit`, `--judge-dir`.
`--sample N` picks a fixed, hash-ordered subset whose answers the full run reuses from the cache.

## Output records

One line per scored question per strategy run, with the item fields (ids, question, gold,
extracted answer, benchmark metadata, deterministic scores) plus `answer_score`, `answer_class`,
`answer_reason`, `ctx_score`, `ctx_class`, `ctx_supporting_ids`, `ctx_quote`, `ctx_excerpts`,
and per call `parse_status`, `raw_output`, `latency_s`, `cache_hit`, `judge_backend`.
`run_info.json` holds model, backend mix, prompt hashes, cutoffs hash, counts, histograms,
excluded runs and backend usage.

AMA v2 replaced v1 after the first full run: v1's bare yes/no marked answers that matched the
gold's SQL "no" because they lacked the gold's explanation; v2 grades only the facts the question
asks for, with few-shot examples written for agent trajectories (not taken from the benchmark).

Caveats: the judge is a different model from the Selene runs, so scores are not comparable
across judges; compare strategies only on items present for all of them (AMA: RAG/Episodic have
59 episodes, MEM1 66).
