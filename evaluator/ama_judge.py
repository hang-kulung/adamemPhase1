"""Optional post-run AMA binary judge helpers (disabled unless explicitly configured)."""
from __future__ import annotations

import re

AMA_JUDGE_PROMPT_TEMPLATE = """You are an expert evaluator. You will be given a question, a reference answer, and a predicted answer.
Your task is to determine if the predicted answer is correct based on:
1. Factual correctness compared to the reference
2. Completeness of the answer
3. Relevance to the question

{context}

Question: {question}

Reference Answer: {reference_answer}

Predicted Answer: {predicted_answer}

Is the predicted answer correct? Respond with ONLY "yes" or "no". Do not include any thinking process, explanation, or additional text.

Answer:<think></think>"""


def build_ama_judge_prompt(question: str, reference_answer: str, predicted_answer: str,
                           *, task_type: str = "", episode_id: str = "",
                           task_description: str = "") -> str:
    context = "\n".join(part for part in (
        f"Task Type: {task_type}" if task_type else "",
        f"Episode ID: {episode_id}" if episode_id else "",
        f"Task Context: {task_description}" if task_description else "",
    ) if part)
    return AMA_JUDGE_PROMPT_TEMPLATE.format(
        context=context, question=question, reference_answer=reference_answer,
        predicted_answer=predicted_answer)


def parse_ama_judgment(response: str) -> bool | None:
    """Mirror the upstream yes/no parsing; return None when no verdict is present."""
    clean = re.sub(r"<think>.*?</think>", "", response, flags=re.DOTALL | re.IGNORECASE).strip().lower()
    yes = list(re.finditer(r"\byes\b", clean))
    no = list(re.finditer(r"\bno\b", clean))
    yes_pos = yes[-1].start() if yes else -1
    no_pos = no[-1].start() if no else -1
    if yes_pos == no_pos:
        return None
    return yes_pos > no_pos
