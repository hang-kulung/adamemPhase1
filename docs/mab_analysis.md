# MemoryAgentBench Phase 5 analysis

## Commands

Run the model-free analysis after an MAB experiment has evaluated:

```bash
python scripts/analyze_mab.py experiments_mab_dev
python scripts/summarize_mab.py experiments_mab_dev --datasets datasets_mab_dev
```

`analyze_mab.py` writes `analysis_mab.json`, `analysis_mab.txt`, and
`analysis_mab_questions.csv` under the experiment root. It reads only saved run
artifacts and makes no model calls. `summarize_mab.py` prints run statuses,
per-run metrics, available analysis results, and optional label dataset metadata.

## Metrics and limits

- Primary success is MemoryAgentBench's normalized substring exact match;
  strict exact match is reported as a diagnostic.
- Summaries are provided overall, by single-hop/multi-hop subset, and by
  nominal context length. Pairwise comparisons use questions shared by the
  compared strategies and report both/only-A/only-B/neither plus a two-sided
  exact sign test.
- Wilson intervals and paired tests are question-level. They do not account
  for correlations among questions sharing the same context; treat them as
  descriptive, especially on small pilots.
- The selected FactConsolidation rows do not provide gold evidence positions
  or structured old-answer annotations. The report marks evidence coverage as
  unavailable and does not calculate evidence-conditioned reader skill,
  evidence recall, or stale-answer accuracy. Do not infer these from question
  wording or serial facts.
- Phase 4's mock output is a plumbing check only. Mock answers are not model
  performance. In the current dev output, each strategy has 10 questions and
  zero successes; read-Memory-MLP labels are all ties, and evidence-based
  label fields cannot be interpreted as evidence quality without annotations.

The MAB analysis scripts are additive. They do not edit or replace the LoCoMo
analysis scripts or their output names.
