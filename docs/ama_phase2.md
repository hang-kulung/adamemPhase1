# AMA-Bench Phase 2: proxy scoring

## Deterministic proxy

Added [`evaluator/ama_metrics.py`](../evaluator/ama_metrics.py) with scoring version `ama_proxy_v1`, then added an `ama_match` dispatch in [`evaluator/evaluator.py`](../evaluator/evaluator.py). It extracts MEM1 `<answer>` blocks using the existing LoCoMo helper, normalizes text with the existing LoCoMo normalization (lowercase, punctuation and articles removed), and records:

- normalized exact match and normalized phrase containment;
- token F1, used as `answer_accuracy` and also recorded as `f1`;
- numeric equivalence when the gold contains a number, recognizing digits and common English number words;
- abstention, answer/gold token counts, question type, and scoring version.

Headline proxy success is numeric equivalence when the gold answer is only a number (e.g. `3` or `three`). Otherwise it is token F1 ≥ 0.5, or normalized full-answer containment for golds of at most five tokens. Abstentions always fail. `success_lenient` preserves a diagnostic verdict for aggregate tooling; `content_hit` means normalized gold phrase containment or numeric equivalence. These are mechanical proxy rules, not the official judge. They are most informative for direct recall/value answers (especially A); token overlap is a weak proxy for causal explanation and abstraction (B/D), and none of these scores should be presented as official AMA-Bench accuracy.

## Optional judge hook

Added [`evaluator/ama_judge.py`](../evaluator/ama_judge.py) and [`scripts/judge_ama.py`](../scripts/judge_ama.py). The script reads saved responses from one completed run and writes a separate `ama_judge_scores_<kind>.json` sidecar; it never edits proxy evaluation artifacts. It uses the upstream binary-judge prompt and records the exact prompt, judge name, and raw verdict per query. Supported kinds are `local_same_model` and OpenAI-compatible `api` (`base_url`, `model`, and `api_key_env` in the judge config). The API key is read from the named environment variable and is never placed in the output.

The config remains disabled by default:

```yaml
evaluation:
  judge:
    enabled: false
    kind: none  # none | local_same_model | api
    config: null
```

To run a judge later, use a copied config with `enabled: true` and the chosen kind. This phase did not run a local or API judge and did not enable either. The base runner continues to use only the deterministic proxy.

## Validation

- `python -m pytest tests/test_ama.py -q`: 8 passed, 1 skipped (the optional real-data test skips in base Python because the Qwen tokenizer is not cached there).
- `python tests/test_scoring_v2.py`: passed; existing LoCoMo scoring code and semantics remain untouched.
- `py_compile` for the new scorer, judge helpers/script, evaluator dispatch, and AMA tests: passed.
- No judge model or external API request was run.

## Phase 2 gate

The proxy scorer and disabled post-run judge hook are complete. Phase 3 is the prompt and ingestion-limit audit; no prompt or agent observation behavior was changed in this phase.
