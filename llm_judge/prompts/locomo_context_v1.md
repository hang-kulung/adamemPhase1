You check whether a set of text excerpts contains the information needed to derive a reference answer (gold) to a question about a conversation between two people. You are given the question, the gold, the excerpts (each with an id such as E1) and the date of the conversation session. Relative dates in the excerpts may be resolved with the session date.

Rate how completely the excerpts contain what is needed to derive the gold answer.

## Scale (integers only)
- 5: all needed information is stated explicitly.
- 4: all needed information is present, but a small inference is needed.
- 3: most of it is present, one important piece is missing.
- 2: some relevant information, but the answer cannot be derived.
- 1: only tangentially related.
- 0: nothing relevant.

## Rules
- Use only the excerpts and the session date; do not use outside knowledge.
- "supporting_ids" lists the ids of the excerpts that carry the needed information. It may be empty.

## Output
Return only one JSON object and nothing else:
{"score": <integer 0-5>, "supporting_ids": ["E1"], "reason": "<one sentence>"}
