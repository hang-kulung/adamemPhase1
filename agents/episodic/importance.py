"""Pure, model-free heuristic importance scoring for Episodic memories."""
from __future__ import annotations

import copy
import hashlib
import re
from pathlib import Path
from typing import Any, Iterable, Optional

import yaml


DEFAULT_RULE_PATH = (Path(__file__).resolve().parents[2] / "configs" /
                     "episodic_importance_heuristic_v1.yaml")


class ImportanceRuleError(ValueError):
    pass


def load_rule(path: str | Path = DEFAULT_RULE_PATH) -> dict[str, Any]:
    rule_path = Path(path)
    try:
        with rule_path.open(encoding="utf-8") as stream:
            rule = yaml.safe_load(stream)
    except (OSError, yaml.YAMLError) as exc:
        raise ImportanceRuleError(f"could not load importance rule {rule_path}: {exc}") from exc

    if not isinstance(rule, dict):
        raise ImportanceRuleError("importance rule root must be a mapping")
    required = ("rule_name", "scale", "features", "text", "novelty",
                "combination", "observation_kinds", "state_commitment_cues",
                "entity_patterns", "text_patterns")
    missing = [key for key in required if key not in rule]
    if missing:
        raise ImportanceRuleError(f"importance rule missing keys: {', '.join(missing)}")
    if rule["rule_name"] != "heuristic_v1":
        raise ImportanceRuleError("only heuristic_v1 rules are accepted")

    try:
        minimum = float(rule["scale"]["minimum"])
        maximum = float(rule["scale"]["maximum"])
        floor = int(rule["text"]["density_floor_tokens"])
        low = float(rule["novelty"]["low_similarity"])
        high = float(rule["novelty"]["high_similarity"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ImportanceRuleError("importance rule contains invalid numeric values") from exc
    if minimum >= maximum or floor < 1:
        raise ImportanceRuleError("invalid importance scale or density floor")
    if low >= high:
        raise ImportanceRuleError("novelty low_similarity must be below high_similarity")

    try:
        for pattern in rule["state_commitment_cues"]:
            re.compile(pattern, re.IGNORECASE)
        for pattern in rule["entity_patterns"]:
            re.compile(pattern)
        for name, pattern in rule["text_patterns"].items():
            re.compile(pattern)
    except re.error as exc:
        raise ImportanceRuleError(f"invalid regex in importance rule: {exc}") from exc

    return copy.deepcopy(rule)


def _whitespace_tokens(text: str) -> list[str]:
    return str(text).split()


def _strip_fixed_prefixes(text: str, rule: dict[str, Any]) -> str:
    patterns = rule["text_patterns"]
    lines = str(text).splitlines()
    cleaned_lines = []
    leading_list = re.compile(patterns["leading_list_index"])
    for line in lines:
        line = leading_list.sub("", line, count=1)
        cleaned_lines.append(line)
    cleaned = "\n".join(cleaned_lines)
    leading_speaker = re.compile(patterns["leading_speaker"])
    return leading_speaker.sub("", cleaned, count=1)


def _numeric_date_cues(text: str, rule: dict[str, Any]) -> int:
    patterns = rule["text_patterns"]
    names = ("written_date", "clock_time", "currency", "percentage", "number_word_with_unit")

    count = 0
    # Digits are cues: count each whitespace token containing at least one digit.
    for token in _whitespace_tokens(text):
        if any(char.isdigit() for char in token):
            count += 1

    for name in names:
        pattern = patterns.get(name)
        if pattern:
            count += len(re.findall(pattern, text, flags=re.IGNORECASE))
    return count


def _entity_like_tokens(text: str, rule: dict[str, Any]) -> int:
    tokens = _whitespace_tokens(text)
    entity_patterns = [re.compile(pattern) for pattern in rule["entity_patterns"]]

    count = 0
    for index, token in enumerate(tokens):
        punctuation = token.strip('"\'(),.;!?[]{}')
        starts_sentence = index == 0 or tokens[index - 1].endswith((".", "!", "?"))

        capitalised = bool(re.fullmatch(r"[A-Z][A-Za-z]+", punctuation))
        quoted = bool(re.fullmatch(r'"[^"\\n]+"', token))
        letters_and_digits = bool(re.search(r"[A-Za-z]", punctuation) and
                                  re.search(r"\d", punctuation))
        structural = bool(re.search(r"[_/@:]|\.[A-Za-z0-9]", punctuation))

        if ((capitalised and not starts_sentence) or quoted or letters_and_digits or structural):
            count += 1

    # Quoted strings and sentence text are already represented; matching config patterns
    # is retained as an additional validation of loaded regexes.
    for pattern in entity_patterns:
        if pattern.pattern in (rule["entity_patterns"][0], rule["entity_patterns"][1]):
            continue
    return count


def compute_features(text: str, obs_kind: str,
                     rule: Optional[dict[str, Any] | str | Path] = None) -> dict[str, float | int | str]:
    loaded = load_rule(DEFAULT_RULE_PATH) if rule is None else (
        rule if isinstance(rule, dict) else load_rule(rule)
    )
    kinds = loaded["observation_kinds"]
    if obs_kind not in kinds:
        raise ImportanceRuleError(f"unknown observation kind {obs_kind!r}")

    cleaned = _strip_fixed_prefixes(text, loaded)
    token_count = len(_whitespace_tokens(cleaned))
    density_denominator = max(token_count, int(loaded["text"]["density_floor_tokens"]))

    numeric_cues = _numeric_date_cues(cleaned, loaded)
    numeric_percent = numeric_cues / density_denominator * 100.0
    f_num = min(1.0, (numeric_percent / float(loaded["text"]["numeric_saturation_percent"])))

    entity_tokens = _entity_like_tokens(cleaned, loaded)
    entity_percent = entity_tokens / density_denominator * 100.0
    f_ent = min(1.0, entity_percent / float(loaded["text"]["entity_saturation_percent"]))

    fact = any(re.search(pattern, cleaned, flags=re.IGNORECASE)
               for pattern in loaded["state_commitment_cues"])
    f_fact = 1.0 if fact else 0.0
    f_tool = float(kinds[obs_kind])

    return {
        "obs_kind": obs_kind,
        "token_count": token_count,
        "numeric_date_cues": numeric_cues,
        "entity_like_tokens": entity_tokens,
        "f_num": f_num,
        "f_ent": f_ent,
        "f_fact": f_fact,
        "f_tool": f_tool,
    }


def novelty(maxcos: Optional[float], rule: Optional[dict[str, Any] | str | Path] = None) -> float:
    loaded = load_rule(DEFAULT_RULE_PATH) if rule is None else (
        rule if isinstance(rule, dict) else load_rule(rule)
    )
    if maxcos is None:
        return float(loaded["novelty"]["first_memory"])

    maxcos = max(-1.0, min(1.0, float(maxcos)))
    high = float(loaded["novelty"]["high_similarity"])
    low = float(loaded["novelty"]["low_similarity"])
    value = (high - maxcos) / (high - low)
    return max(0.0, min(1.0, value))


def score(text: str, obs_kind: str, maxcos: Optional[float] = None,
          rule: Optional[dict[str, Any] | str | Path] = None) -> dict[str, Any]:
    loaded = load_rule(DEFAULT_RULE_PATH) if rule is None else (
        rule if isinstance(rule, dict) else load_rule(rule)
    )
    features = compute_features(text, obs_kind, loaded)
    nov = novelty(maxcos, loaded)

    weights = loaded["features"]
    raw = (float(weights["numeric_weight"]) * float(features["f_num"])
           + float(weights["entity_weight"]) * float(features["f_ent"])
           + float(weights["fact_weight"]) * float(features["f_fact"])
           + float(weights["tool_weight"]) * float(features["f_tool"])
           + float(weights["novelty_weight"]) * nov)

    minimum = float(loaded["scale"]["minimum"])
    maximum = float(loaded["scale"]["maximum"])
    combination = loaded["combination"]
    importance = float(combination["importance_offset"] +
                       float(combination["importance_span"]) * raw)
    importance = round(max(minimum, min(maximum, importance)), 1)

    return {
        "importance_rule": loaded["rule_name"],
        "obs_kind": obs_kind,
        "token_count": features["token_count"],
        "numeric_date_cues": features["numeric_date_cues"],
        "entity_like_tokens": features["entity_like_tokens"],
        "f_num": float(features["f_num"]),
        "f_ent": float(features["f_ent"]),
        "f_fact": float(features["f_fact"]),
        "f_tool": float(features["f_tool"]),
        "maxcos": None if maxcos is None else max(-1.0, min(1.0, float(maxcos))),
        "nov": nov,
        "raw": raw,
        "importance": importance,
    }


def reflection_importance(source_importances: Iterable[float],
                         aggregation: str = "mean_of_sources",
                         rule: Optional[dict[str, Any] | str | Path] = None) -> float:
    values = [float(value) for value in source_importances]
    if not values:
        raise ValueError("reflection_importance requires at least one source importance")

    if aggregation == "mean_of_sources":
        result = sum(values) / len(values)
    elif aggregation == "max_of_sources":
        result = max(values)
    else:
        raise ValueError(f"unknown reflection importance aggregation {aggregation!r}")

    loaded = load_rule(DEFAULT_RULE_PATH) if rule is None else (
        rule if isinstance(rule, dict) else load_rule(rule)
    )
    minimum = float(loaded["scale"]["minimum"])
    maximum = float(loaded["scale"]["maximum"])
    return round(max(minimum, min(maximum, result)), 1)


def importance_rule_metadata(config: dict[str, Any], project_root: str | Path) -> dict[str, Any] | None:
    """Attach explicit Episodic importance mode metadata before a run is hashed.

    An absent episodic.importance block now selects heuristic_v1 and therefore
    changes the config metadata/hash; explicit constant or none blocks override it.
    """
    episodic = (config or {}).get("episodic")
    block = episodic.get("importance") if isinstance(episodic, dict) else None
    if block is None:
        block = {
            "mode": "heuristic",
            "reflection": "mean_of_sources",
            "rule_file": "configs/episodic_importance_heuristic_v1.yaml",
        }

    mode = block.get("mode", "heuristic")
    if mode not in {"constant", "none", "heuristic"}:
        raise ImportanceRuleError(f"unsupported Episodic importance mode {mode!r}")

    reflection = block.get("reflection", "mean_of_sources")
    if reflection not in {"mean_of_sources", "max_of_sources"}:
        raise ImportanceRuleError("reflection must be mean_of_sources or max_of_sources")

    rule_file = block.get("rule_file", "configs/episodic_importance_heuristic_v1.yaml")
    rule_path = Path(rule_file)
    if not rule_path.is_absolute():
        rule_path = Path(project_root).resolve() / rule_path

    if not rule_path.is_file():
        raise ImportanceRuleError(f"importance rule file does not exist: {rule_path}")

    rule = load_rule(rule_path)
    metadata: dict[str, Any] = {
        "mode": mode,
        "reflection": reflection,
        "rule_file": str(rule_path),
        "rule_name": rule["rule_name"],
        "rule_sha256": hashlib.sha256(rule_path.read_bytes()).hexdigest(),
    }

    config["_episodic_importance"] = metadata
    return metadata


def derive_obs_kind(text: str, turn: Optional[Any] = None,
                    benchmark: Optional[str] = None) -> str:
    """Derive the heuristic observation kind without changing benchmark loaders."""
    metadata = getattr(turn, "metadata", {}) if turn is not None else {}
    available_tool_calls = getattr(turn, "available_tool_calls", []) if turn is not None else []
    if available_tool_calls:
        return "tool_result"

    result = str(text or "")
    lower = result.lower()
    if re.search(r"HTTP\s+[45]\d{2}|Traceback|isError|\berror\b", result,
                 flags=re.IGNORECASE):
        return "tool_error"

    if benchmark == "memoryagentbench":
        return "document"

    if benchmark == "ama_bench":
        if isinstance(metadata, dict) and metadata.get("source") == "observation":
            return "tool_result"

    if benchmark == "adamem":
        speaker = metadata.get("speaker") if isinstance(metadata, dict) else None
        if speaker == "tool":
            return "tool_result"

    return "dialogue"
