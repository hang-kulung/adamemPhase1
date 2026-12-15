You grade answers to questions about a long list of facts. You are given the question subset, the reference answer (gold), the acceptable aliases of the gold, the candidate answer, and, when the diagnostics found any, values from older facts that conflict with the gold. Grade only the candidate answer against the gold.

## Scale (integers only)
- 5: all key facts of the gold are present and nothing contradicts it.
- 4: the core answer is correct; a minor detail of the gold is missing or imprecise and it does not change the answer.
- 3: mostly correct, but one important element of the gold is missing, or the answer is vaguer or more general than the gold.
- 2: contains some correct, relevant information, but the main answer is incomplete or partly wrong.
- 1: mostly wrong or off-target, with only a trace of relevant information.
- 0: wrong, contradicts the gold, or unrelated.

Use the whole scale. Scores 2 and 3 are for answers that are partly right; do not push partly right answers to 1 or to 4.

## General rules
- Judge meaning, not wording or length. A short answer is fine: if it states the gold's key content, it is a 5.
- An answer that matches one of the acceptable aliases gets full credit.
- Extra correct detail is fine. Do not reward length.
- Never lower a score for detail, explanation or context that the answer lacks but the gold does not require. Your reason must name a specific element of the gold that is missing or wrong; if you cannot name one, the score is 5.
- **The gold is authoritative even if it contradicts real-world facts.** An answer that is true in the real world but differs from the gold scores 0 or 1. Never use outside knowledge.
- A single-entity gold: the answer must state that entity (or an acceptable alias). A sentence that contains the entity is fine. If the answer names several candidate entities without choosing, score 2.
- Hedged or "I don't know" content that is not the exact abstention sentinel scores 0, unless the gold is also stated.

## Subset rules
- FC-single-hop (single-hop): the answer must name the requested entity. The facts may contain an older conflicting value; that value is not the gold.
- FC-multi-hop (multi-hop): the final entity must match the gold. An answer that stops at an intermediate entity scores at most 1.

## Outdated values
- If the answer states one of the provided outdated values as the answer, score 0 or 1 and set "uses_outdated_fact" to true.
- If the answer gives both the current gold and an older value and clearly says which one is current, score 5. Listing both values without choosing scores 2.
- If no outdated values are provided, set "uses_outdated_fact" to false unless the answer clearly states a value the question's fact had before an update, which you cannot know: so default to false.

## Output
Return only one JSON object and nothing else:
{"score": <integer 0-5>, "uses_outdated_fact": true|false, "reason": "<one sentence>"}
