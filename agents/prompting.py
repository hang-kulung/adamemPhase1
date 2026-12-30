"""Tagged plain-text prompts for the base-model agents (RAG and Episodic).

These agents run on the plain base Qwen2.5-7B. Its chat-template tokens
(<|im_start|>, <|im_end|>) are untrained (scripts/checks/check_special_token_rows.py),
so the input is plain text made of ordinary-token tags:

    <system>
    {agent system prompt}

    {benchmark rule, only when the turn carries one (MAB, AMA)}
    </system>

    <user>
    {question}
    </user>

    <memories>
    {retrieved memories}
    </memories>

    <output>                     <- prefilled: the prompt ends here

The model writes the answer and "</output>"; generation stops at "</output>".
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Optional, Sequence

from llm.qwen_wrapper import GenerationResult, LLMBackend

PROMPT_FORMAT = "tagged_prefill_v1"
BLOCK_SEPARATOR = "\n\n"
ANSWER_OPEN = "<output>"
ANSWER_CLOSE = "</output>"
# Turn metadata key holding a benchmark's answer rule (set by the MAB and AMA loaders on every
# turn). All three agents append it to their system prompt; it never goes into <user>.
BENCHMARK_RULE_KEY = "benchmark_rule"


def block(tag: str, content: str) -> str:
    return f"<{tag}>\n{content}\n</{tag}>"


def load_prompt(path: str | Path) -> str:
    text = Path(path).read_text(encoding="utf-8").strip()
    if not text:
        raise ValueError(f"prompt file is empty: {path}")
    return text


def render(system: str, sections: Sequence[tuple[str, str]]) -> str:
    """Everything before the prefilled answer tag (ends with the block separator)."""
    parts = [block("system", system)] + [block(tag, content) for tag, content in sections]
    return BLOCK_SEPARATOR.join(parts) + BLOCK_SEPARATOR


def system_with_rule(system: str, rule: Optional[str] = None) -> str:
    """The agent's own system prompt, then (after a blank line) the benchmark rule, if any."""
    if rule and rule.strip():
        return f"{system}\n\n{rule.strip()}"
    return system


MEMORY_ORDERS = ("rank", "time")      # how retrieved memories are listed: best match first, or oldest first


def check_memory_order(value: str) -> str:
    if value not in MEMORY_ORDERS:
        raise ValueError(f"memory_order must be one of {MEMORY_ORDERS}, got {value!r}")
    return value


def oldest_first(items: Sequence[dict[str, Any]], stored_ids: Sequence[str]) -> list[dict[str, Any]]:
    """Copies of the retrieved items in the order they were stored, numbered 1..n for the prompt.
    The items themselves keep their retrieval rank, which the evaluators use."""
    position = {memory_id: n for n, memory_id in enumerate(stored_ids)}
    ordered = sorted(items, key=lambda item: position[item["memory_id"]])
    return [{**item, "rank": n} for n, item in enumerate(ordered, 1)]


def generate_answer(llm: LLMBackend, prompt: str, max_new_tokens: int,
                    temperature: float) -> tuple[GenerationResult, str, dict[str, Any]]:
    """Generate with the answer tag prefilled. Returns (raw result, full response, diagnostics).

    The full response is "<output>" + what the model wrote, so `prompt + response` is exactly
    the token sequence the model saw and produced (used for hidden states), and the
    evaluators' <output>...</output> extraction works unchanged. An answer whose tag never
    closes is left as-is and flagged (closed_tag=False), never repaired.
    """
    result = llm.generate(prompt + ANSWER_OPEN, max_new_tokens, temperature, stop=[ANSWER_CLOSE])
    continuation = result.response
    closed = ANSWER_CLOSE in continuation
    answer = continuation.split(ANSWER_CLOSE, 1)[0].strip()
    if closed:
        continuation = continuation[:continuation.index(ANSWER_CLOSE) + len(ANSWER_CLOSE)]
    diagnostics = {
        "prompt_format": PROMPT_FORMAT,
        "answer_prefill": ANSWER_OPEN,
        "closed_tag": closed,
        "format_ok": closed and bool(answer),
        "parsed_output": answer if closed else None,
        "prompt_tokens": result.prompt_tokens,
        "completion_tokens": result.completion_tokens,
        "attention_kernel": result.attention_kernel,
    }
    return result, ANSWER_OPEN + continuation, diagnostics
