"""Prompt builders shared by the agents (kept in one place so prompt_version is easy to bump)."""

PROMPT_VERSION = "prompt_v2_locomo"


def query_prompt(context_label: str, context: str, question: str) -> str:
    ctx = context.strip() or "(nothing retrieved)"
    return (
        "Answer the question using only the memory below. "
        "If the memory does not contain the answer, say \"No information available\". "
        "Answer in a few words.\n\n"
        f"{context_label}:\n{ctx}\n\n"
        f"Question: {question}\n"
        "Answer:"
    )
