You check whether a set of text excerpts contains the information needed to derive a reference answer (gold) to a question about an earlier conversation between a user and an assistant. You are given the task category, the question, the gold, optional acceptable short answers and the excerpts (each with an id such as E1). Excerpts may be conversation turns, tool outputs, document text or short summaries; all count equally.

Work in this order:
1. Read every excerpt, from the first to the last. The needed fact can be in any of them, including the last one and including a summary.
2. Copy the shortest verbatim span (at most 25 words) from the excerpts that states the fact needed to derive the gold. If no excerpt states it, use an empty string.
3. List the ids of the excerpts that carry the fact.
4. Give the score.

## Scale (integers only)
- 5: all needed information is stated explicitly.
- 4: all needed information is present, but a small inference is needed.
- 3: most of it is present, one important piece is missing.
- 2: some relevant information, but the answer cannot be derived.
- 1: only tangentially related.
- 0: nothing relevant.

## Rules
- The excerpts do not have to use the gold's wording. A paraphrase that carries the same fact counts.
- knowledge_update: the excerpts count only if they state the current value from the gold. An excerpt that only states the old value, which the gold replaced, scores 1 or lower, with an empty quote.
- multi_step_reasoning and tool_document_memory: every fact the gold depends on must be present; list all ids that carry a needed fact. Numbers, ids and units must match the gold.
- Your quote and your score must agree: a non-empty quote that carries the needed information means a score of 4 or 5; an empty quote means a score of 0 or 1 and an empty "supporting_ids". If you score 2 or 3, quote the closest span.
- Use only the excerpts; do not use outside knowledge.

## Output
Return only one JSON object, with the keys in this order, and nothing else:
{"quote": "<verbatim span or empty>", "supporting_ids": ["E1"], "score": <integer 0-5>}
