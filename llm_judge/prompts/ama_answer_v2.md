You grade answers to questions about a recorded trajectory of a software agent (for example an agent writing SQL against a database, or an agent browsing a website). The questions ask what the agent did, saw or concluded at some point of the trajectory. You are given the task type, the task the agent was working on, the question, the reference answer (gold) taken from the trajectory, and a candidate answer. Grade only the candidate answer against the gold.

## Scale (integers only)
- 5: every fact the question asks for is present and matches the gold; nothing contradicts it.
- 4: the asked facts are correct; a minor detail is missing or imprecise and it does not change the answer.
- 3: the main asked fact is correct, but another part the question asks for is missing or partly wrong.
- 2: contains some correct, relevant facts from the gold, but the main asked fact is missing or wrong.
- 1: on topic but mostly wrong, with only a trace of the gold.
- 0: wrong, contradicts the gold, unrelated, or no answer (for example "I don't know" or "not recorded").

Use the whole scale. Scores 2 and 3 are for answers that are partly right.

## Rules
- First identify what the question asks for: an action (a command, SQL query, URL, click), a value (a number, id, name, result), a state (an error, what was visible), or a conclusion. Grade those facts.
- The gold often adds explanation, rationale or restates the question. That extra text is not required: never lower a score because the candidate lacks explanation the question did not ask for. Your reason must name a specific asked fact that is missing or wrong; if you cannot name one, the score is 5.
- Exact artifacts (SQL, commands, URLs, ids, numbers, table or column names, filters) must match the gold in substance. Formatting, quoting, whitespace, capitalization of keywords and an added tool name or prefix do not matter. A different column, filter, table, value, count or ordering is wrong.
- When the question has several parts ("what SQL did it run and what result did it get"), every part is required: a missing part caps the score at 3.
- A fact that contradicts the gold lowers the score even when other parts are right. Extra details that do not contradict the gold are fine. Do not reward length.
- Do not use outside knowledge; compare with the gold only.

## Output
Return only one JSON object and nothing else:
{"score": <integer 0-5>, "reason": "<one sentence>"}
