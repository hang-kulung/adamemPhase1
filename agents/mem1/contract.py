"""Config-driven renderer and parser for the MEM1 contract (v1.3, SFT training layout).

This module does not call a model or execute tools. Tag names, input order,
allowed output sections, and validation rules are read from the YAML contract.
"""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Optional

import yaml

from agents.prompting import system_with_rule


class ContractError(ValueError):
    """The contract file or a supplied contract value is invalid."""


@dataclass
class TagBlock:
    name: str
    content: str
    start: int
    end: int
    depth: int
    closed: bool


@dataclass
class ParsedContinuation:
    raw: str
    blocks: list[TagBlock]
    malformed: bool
    state_values: list[str]
    alternative_values: dict[str, list[str]]


def compact_json(value: Any) -> str:
    """JSON exactly as in the SFT data: compact separators, non-ASCII kept as-is."""
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ContractError(message)


def _validate_contract(data: Any) -> dict[str, Any]:
    _require(isinstance(data, dict), "contract root must be a mapping")
    _require(isinstance(data.get("contract_version"), str), "contract_version must be a string")

    input_tags = data.get("input_tags")
    _require(isinstance(input_tags, list) and input_tags, "input_tags must be a non-empty list")
    names: set[str] = set()
    for index, tag in enumerate(input_tags):
        _require(isinstance(tag, dict), f"input_tags[{index}] must be a mapping")
        name = tag.get("name")
        _require(isinstance(name, str) and re.fullmatch(r"[A-Za-z_][A-Za-z0-9_.-]*", name) is not None,
                 f"input_tags[{index}].name is invalid")
        _require(name not in names, f"duplicate input tag name: {name}")
        names.add(name)
        _require(isinstance(tag.get("required"), bool), f"input tag {name} requires boolean required")
        _require(isinstance(tag.get("repeatable"), bool), f"input tag {name} requires boolean repeatable")
        _require(tag.get("format") in ("text", "json"), f"input tag {name} format must be text or json")
        _require(isinstance(tag.get("source"), str) and tag["source"], f"input tag {name} requires source")

    output = data.get("output_tags")
    _require(isinstance(output, dict), "output_tags must be a mapping")
    state_tag = output.get("state_tag")
    alternatives = output.get("alternatives")
    _require(isinstance(state_tag, str) and state_tag, "output_tags.state_tag must be a tag name")
    _require(isinstance(alternatives, list) and len(alternatives) >= 2
             and all(isinstance(x, str) and x for x in alternatives),
             "output_tags.alternatives must contain tag names")
    _require(len(set(alternatives)) == len(alternatives), "output alternative tags must be unique")
    _require(state_tag not in alternatives, "state tag cannot also be a response alternative")
    exactly_one_of = output.get("exactly_one_of", alternatives)
    _require(isinstance(exactly_one_of, list) and exactly_one_of
             and set(exactly_one_of) == set(alternatives),
             "exactly_one_of must name the configured response alternatives")
    _require(output.get("tool_call_tag") in alternatives,
             "tool_call_tag must be a response alternative")
    _require(isinstance(output.get("order"), list) and output["order"],
             "output_tags.order must be a non-empty list")
    _require(isinstance(output.get("allow_whitespace_between_tags"), bool),
             "allow_whitespace_between_tags must be boolean")
    forbidden = output.get("forbidden_in_output", [])
    _require(isinstance(forbidden, list) and all(isinstance(x, str) for x in forbidden),
             "forbidden_in_output must be a list of tag names")
    _require(isinstance(output.get("tool_call_schema"), dict), "tool_call_schema must be a mapping")

    profiles = data.get("prompt_profiles")
    _require(isinstance(profiles, dict) and profiles, "prompt_profiles must be a mapping")
    _require(all(isinstance(k, str) and isinstance(v, str) for k, v in profiles.items()),
             "prompt_profiles must map profile names to prompt file paths")

    system = data.get("system_prompt")
    _require(isinstance(system, dict) and isinstance(system.get("file"), str)
             and isinstance(system.get("sha256"), str), "system_prompt needs file and sha256")
    layout = data.get("layout")
    _require(isinstance(layout, dict) and all(isinstance(layout.get(k), str) for k in
             ("system_tag", "block_template", "block_separator", "previous_tool_call_prefix")),
             "layout needs system_tag, block_template, block_separator, previous_tool_call_prefix")
    _require(sum(bool(tag.get("follows_tool_call")) for tag in input_tags) <= 1,
             "at most one input tag may follow the re-sent tool call")

    for section in ("ingest", "query", "generation", "validator", "tool_result_schema",
                    "tool_result_block"):
        _require(isinstance(data.get(section), dict), f"{section} must be a mapping")
    _require(data["query"].get("answer_tag") in alternatives,
             "query.answer_tag must be a response alternative")
    framings = data["ingest"].get("framings", {"tool_result": {}})
    _require(isinstance(framings, dict) and framings and set(framings) <= {"tool_result", "user_observation"},
             "ingest.framings must map tool_result / user_observation to settings")
    _require(data["ingest"].get("default_framing", "tool_result") in framings,
             "ingest.default_framing must be one of ingest.framings")
    return data


def _validate_json_shape(value: Any, schema: Mapping[str, Any], label: str) -> Optional[str]:
    expected_type = schema.get("type")
    type_map = {"object": dict, "array": list, "string": str, "boolean": bool, "number": (int, float)}
    py_type = type_map.get(expected_type)
    if py_type is not None:
        # bool is an int subclass; do not allow it as a JSON number.
        if expected_type == "number":
            valid = isinstance(value, (int, float)) and not isinstance(value, bool)
        else:
            valid = isinstance(value, py_type)
        if not valid:
            return f"{label} must be a JSON {expected_type}"
    if isinstance(value, dict):
        required = schema.get("required", [])
        # A property may mark itself optional with `required: false`; only a list names fields.
        for key in (required if isinstance(required, list) else []):
            if key not in value:
                return f"{label} is missing required field {key!r}"
        for key, sub_schema in schema.get("properties", {}).items():
            if key in value and isinstance(sub_schema, dict):
                error = _validate_json_shape(value[key], sub_schema, f"{label}.{key}")
                if error:
                    return error
    return None


class Mem1Contract:
    """Loaded contract plus the prompt renderer and output validator."""

    def __init__(self, data: dict[str, Any], contract_path: Path,
                 prompts_dir: Optional[Path] = None):
        self.data = _validate_contract(data)
        self.path = Path(contract_path)
        self.prompts_dir = (Path(prompts_dir) if prompts_dir is not None
                            else self.path.parent.parent / "agents" / "mem1" / "prompts")
        self._system_prompt: Optional[str] = None

    @classmethod
    def load(cls, path: str | Path, prompts_dir: str | Path | None = None) -> "Mem1Contract":
        contract_path = Path(path)
        try:
            with contract_path.open(encoding="utf-8") as stream:
                data = yaml.safe_load(stream)
        except (OSError, yaml.YAMLError) as exc:
            raise ContractError(f"could not load contract {contract_path}: {exc}") from exc
        return cls(data, contract_path, Path(prompts_dir) if prompts_dir is not None else None)

    @property
    def state_tag(self) -> str:
        return self.data["output_tags"]["state_tag"]

    @property
    def tool_call_tag(self) -> str:
        return self.data["output_tags"]["tool_call_tag"]

    @property
    def alternatives(self) -> list[str]:
        return list(self.data["output_tags"].get(
            "exactly_one_of", self.data["output_tags"]["alternatives"]))

    # --- system prompt -------------------------------------------------------
    def system_prompt(self) -> str:
        """The SFT system prompt, verified against the SHA-256 recorded in the contract."""
        if self._system_prompt is None:
            spec = self.data["system_prompt"]
            path = self.prompts_dir / spec["file"]
            try:
                text = path.read_text(encoding="utf-8").strip()
            except OSError as exc:
                raise ContractError(f"could not read system prompt {path}: {exc}") from exc
            digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
            if digest != spec["sha256"]:
                raise ContractError(f"system prompt {path} changed: sha256 {digest} != {spec['sha256']} "
                                    "(it must stay identical to the SFT training prompt)")
            self._system_prompt = text
        return self._system_prompt

    # --- rendering -------------------------------------------------------------
    def _input_value(self, tag: Mapping[str, Any], values: Mapping[str, Any], mode: str | None) -> Any:
        source = tag["source"]
        if source in values:
            return values[source]
        if (mode == "ingest"
                and source == self.data["ingest"].get("user_source")):
            return self.ingest_user_text()
        if "default" in tag:
            return tag["default"]
        if tag["required"]:
            raise ContractError(f"missing required input source {source!r} for <{tag['name']}>")
        return None

    def _render_value(self, tag: Mapping[str, Any], value: Any) -> str:
        if tag["format"] == "json":
            if isinstance(value, str):
                try:
                    parsed = json.loads(value)
                except json.JSONDecodeError as exc:
                    raise ContractError(f"source {tag['source']!r} is not valid JSON") from exc
                value = parsed
            schema_ref = tag.get("schema")
            if schema_ref:
                schema = self.data.get(schema_ref)
                if not isinstance(schema, dict):
                    raise ContractError(f"input tag {tag['name']} references missing schema {schema_ref!r}")
                error = _validate_json_shape(value, schema, f"source {tag['source']!r}")
                if error:
                    raise ContractError(error)
            return compact_json(value)
        if not isinstance(value, str):
            raise ContractError(f"source {tag['source']!r} for <{tag['name']}> must be text")
        return value

    def block(self, tag: str, content: str) -> str:
        return self.data["layout"]["block_template"].format(tag=tag, content=content)

    def render(self, values: Mapping[str, Any], *, mode: str,
               previous_tool_call: Optional[str] = None, system_rule: Optional[str] = None) -> str:
        """Render the complete model input (system block included) in the SFT layout.

        `previous_tool_call` is the exact <tool_call>...</tool_call> text that produced the
        tool result(s) in `values`; it is placed between <IS> and the first <tool_result>.
        `system_rule` (a benchmark rule) is appended inside the system block, after the SFT
        prompt and a blank line; without it the system block is the SFT prompt unchanged.
        """
        if not isinstance(values, Mapping):
            raise ContractError("input values must be a mapping")
        layout = self.data["layout"]
        separator = layout["block_separator"]
        head = [self.block(layout["system_tag"], system_with_rule(self.system_prompt(), system_rule))]
        tail: list[str] = []
        for tag in self.data["input_tags"]:
            value = self._input_value(tag, values, mode)
            if tag["repeatable"]:
                items = [] if value is None else (value if isinstance(value, list) else [value])
                if tag["required"] and not items:
                    raise ContractError(f"required repeatable input <{tag['name']}> is empty")
            else:
                items = [] if value is None else [value]
                if tag["required"] and not items:
                    raise ContractError(f"required input <{tag['name']}> is empty")
            target = tail if tag.get("follows_tool_call") else head
            target.extend(self.block(tag["name"], self._render_value(tag, item)) for item in items)
        text = separator.join(head)
        if tail:
            text += separator
            if previous_tool_call:
                text += layout["previous_tool_call_prefix"] + previous_tool_call + separator
            text += separator.join(tail)
        elif previous_tool_call:
            raise ContractError("a previous tool call needs at least one tool result")
        return text

    def tool_call_text(self, name: str, arguments: Mapping[str, Any]) -> str:
        """A host-written tool call in the model's own format: <tool_call>{compact json}</tool_call>."""
        tag = self.tool_call_tag
        return f"<{tag}>{compact_json({'name': name, 'arguments': dict(arguments)})}</{tag}>"

    def ingest_framing(self, requested: Optional[str] = None) -> str:
        """The ingest framing to use: `requested` (run config) or the contract default."""
        framings = self.data["ingest"].get("framings", {"tool_result": {}})
        name = requested or self.data["ingest"].get("default_framing", "tool_result")
        if name not in framings:
            raise ContractError(f"unknown ingest framing {name!r}; the contract defines {sorted(framings)}")
        return name

    def observation_user_text(self, observation: str) -> str:
        """<user> content of a user_observation ingest turn."""
        settings = self.data["ingest"]["framings"]["user_observation"] or {}
        return f"{settings.get('user_prefix', 'Observation: ')}{observation}"

    def ingest_stop(self) -> list[str]:
        """Stop strings for ingest generation: the closing state tag when stop_after_state is on."""
        return [f"</{self.state_tag}>"] if self.data["ingest"].get("stop_after_state") else []

    def observation_tool(self) -> dict[str, Any]:
        return dict(self.data["ingest"]["observation_tool"])

    def ingest_user_text(self) -> str:
        relative = self.data["ingest"].get("user_text_file")
        if not relative:
            return "Remember the facts in this conversation; you will be asked questions about it later."
        path = self.prompts_dir / relative
        try:
            text = path.read_text(encoding="utf-8").strip()
        except OSError as exc:
            raise ContractError(f"could not read ingest text {path}: {exc}") from exc
        if not text:
            raise ContractError(f"ingest text file is empty: {path}")
        return text

    def input_tag(self, name: str) -> dict[str, Any]:
        """Return the input-tag definition for a configured tag name."""
        for tag in self.data["input_tags"]:
            if tag["name"] == name:
                return tag
        raise ContractError(f"unknown input tag {name!r}")

    def make_tool_result(self, text: str, is_error: Optional[bool] = None) -> dict[str, Any]:
        """Create one MCP-style text result from its YAML-declared shape."""
        schema = self.data["tool_result_schema"]
        properties = schema.get("properties", {})
        content_field = next((name for name, spec in properties.items()
                              if isinstance(spec, dict) and spec.get("type") == "array"), None)
        error_field = next((name for name, spec in properties.items()
                            if isinstance(spec, dict) and spec.get("type") == "boolean"), None)
        if content_field is None or error_field is None:
            raise ContractError("tool_result_schema must declare array content and boolean error fields")
        block = self.data["tool_result_block"]
        text_block = {block["type_field"]: block["type_value"], block["text_field"]: text}
        value = {content_field: [text_block],
                 error_field: (self.data["ingest"].get("is_error_default", False)
                               if is_error is None else is_error)}
        return value

    def parse_continuation(self, continuation: str) -> ParsedContinuation:
        """Parse XML-like top-level and nested tag spans without assuming tag names."""
        if not isinstance(continuation, str):
            raise ContractError("continuation must be text")
        token_rx = re.compile(r"</?([A-Za-z_][A-Za-z0-9_.-]*)\s*>")
        stack: list[tuple[str, int, int]] = []
        blocks: list[TagBlock] = []
        malformed = False
        for match in token_rx.finditer(continuation):
            token = match.group(0)
            name = match.group(1)
            if token.startswith("</"):
                if not stack or stack[-1][0] != name:
                    malformed = True
                    continue
                open_name, start, depth = stack.pop()
                # Content starts immediately after the matching opening token.
                opening = token_rx.search(continuation, start)
                content_start = opening.end() if opening else start
                blocks.append(TagBlock(open_name, continuation[content_start:match.start()],
                                       start, match.end(), depth, True))
            else:
                stack.append((name, match.start(), len(stack)))
        for name, start, depth in stack:
            opening = token_rx.search(continuation, start)
            content_start = opening.end() if opening else start
            blocks.append(TagBlock(name, continuation[content_start:], start,
                                   len(continuation), depth, False))
            malformed = True
        blocks.sort(key=lambda item: (item.start, -item.depth))
        state_tag = self.state_tag
        alternatives = self.alternatives
        state_values = [b.content for b in blocks if b.name == state_tag]
        alternative_values = {name: [b.content for b in blocks if b.name == name]
                              for name in alternatives}
        return ParsedContinuation(continuation, blocks, malformed, state_values, alternative_values)

    def validate(self, continuation: str, mode: Optional[str] = None) -> dict[str, Any]:
        """Return strict/lenient format flags and detailed contract diagnostics.

        mode="ingest" with ingest.stop_after_state: generation stopped at </IS>, so a reply that is
        exactly one <IS>...</IS> (no response alternative) is strictly valid. `state_closed` says
        whether there is exactly one <IS> and it is closed: only such a state may replace the
        agent's memory (an <IS> cut off at the token cap is never repaired)."""
        parsed = self.parse_continuation(continuation)
        output = self.data["output_tags"]
        validator = self.data["validator"]["strict"]
        state_tag, alternatives = self.state_tag, self.alternatives
        root_blocks = [b for b in parsed.blocks if b.depth == 0]
        state_blocks = [b for b in parsed.blocks if b.name == state_tag]
        alternative_blocks = [b for b in parsed.blocks if b.name in alternatives]
        state_count_ok = len(state_blocks) == output.get("state_count", 1)
        alternative_count_ok = len(alternative_blocks) == 1
        exclusive_ok = sum(len(parsed.alternative_values[name]) for name in alternatives) == 1
        state_root = len([b for b in state_blocks if b.depth == 0]) == len(state_blocks)
        alternative_root = len([b for b in alternative_blocks if b.depth == 0]) == len(alternative_blocks)
        state_nonempty = any(value.strip() for value in parsed.state_values)
        state_only = (mode == "ingest" and bool(self.data["ingest"].get("stop_after_state"))
                      and not alternative_blocks)
        if state_only:
            alternative_count_ok = exclusive_ok = True

        root_order = [b.name for b in root_blocks]
        order_spec = output["order"]
        if state_only:
            order_spec = [part for part in order_spec if part != "response_alternative"]
        expected_order: list[set[str]] = []
        for part in order_spec:
            if part == "response_alternative":
                expected_order.append(set(alternatives))
            elif part == "state_tag":
                expected_order.append({state_tag})
            else:
                expected_order.append({part})
        order_ok = (len(root_order) == len(expected_order)
                    and all(name in accepted for name, accepted in zip(root_order, expected_order))
                    and state_root and alternative_root)
        gaps_ok = True
        if root_blocks:
            gaps: list[str] = [continuation[:root_blocks[0].start]]
            gaps.extend(continuation[a.end:b.start] for a, b in zip(root_blocks, root_blocks[1:]))
            gaps.append(continuation[root_blocks[-1].end:])
            if output.get("allow_whitespace_between_tags", True):
                gaps_ok = all(not gap.strip() for gap in gaps)
            else:
                gaps_ok = all(gap == "" for gap in gaps)

        forbidden = set(output.get("forbidden_in_output", []))
        allowed = {state_tag, *alternatives}
        no_forbidden = not any(b.name in forbidden for b in parsed.blocks)
        no_unknown = all(b.name in allowed for b in parsed.blocks)
        no_nested = all(b.depth == 0 for b in parsed.blocks)
        tool_json_ok = True
        tool_name = output.get("tool_call_tag")
        tool_values = parsed.alternative_values.get(tool_name, [])
        tool_call_payload = None
        if tool_values:
            tool_json_ok = False
            try:
                value = json.loads(tool_values[0].strip())
                tool_call_payload = value
                tool_json_ok = _validate_json_shape(
                    value, output["tool_call_schema"], f"<{tool_name}> payload") is None
            except (json.JSONDecodeError, TypeError):
                pass

        flags = {
            "state_count_ok": state_count_ok,
            "alternative_count_ok": alternative_count_ok,
            "alternative_exclusive_ok": exclusive_ok,
            "tag_order_ok": order_ok,
            "tool_call_json_ok": tool_json_ok,
            "no_forbidden_tags": no_forbidden,
            "no_unknown_tags": no_unknown,
            "whitespace_only_between_root_sections": gaps_ok,
            "no_nested_sections": no_nested,
            "non_empty_state": state_nonempty,
            "well_formed_tags": not parsed.malformed and all(b.closed for b in parsed.blocks),
            "well_formed_tags": not parsed.malformed and all(b.closed for b in parsed.blocks),
            "state_nonempty": state_nonempty,
        }
        required_flags = {
            "exactly_one_state": state_count_ok,
            "exactly_one_response_alternative": alternative_count_ok,
            "response_alternative_exclusive": exclusive_ok,
            "state_precedes_response": order_ok,
            "valid_tool_call_json": tool_json_ok,
            "no_forbidden_tags": no_forbidden,
            "no_unknown_tags": no_unknown,
            "whitespace_only_between_root_sections": gaps_ok,
            "no_nested_sections": no_nested,
            "non_empty_state": state_nonempty,
            "well_formed_tags": not parsed.malformed and all(b.closed for b in parsed.blocks),
        }
        enabled = [key for key, active in validator.items() if active]
        format_ok = all(required_flags.get(key, False) for key in enabled)
        lenient_rules = self.data["validator"].get("lenient", {})
        lenient_ok = (state_nonempty if lenient_rules.get("non_empty_state_extractable", True)
                      else bool(state_blocks))
        return {
            "format_ok": format_ok,
            "lenient_ok": lenient_ok,
            "n_is": len(state_blocks),
            "state_closed": len(state_blocks) == 1 and state_blocks[0].closed,
            "has_tool_call": bool(parsed.alternative_values.get(output.get("tool_call_tag"))),
            "has_output": bool(parsed.alternative_values.get(self.data["query"].get("answer_tag"))),
            "tag_order_ok": order_ok,
            "tool_call_json_ok": tool_json_ok,
            "parsed_is": next((x for x in parsed.state_values if x.strip()), ""),
            "parsed_outputs": {k: v for k, v in parsed.alternative_values.items()},
            "parsed_tool_call_json": tool_call_payload,
            "flags": flags,
            "malformed": parsed.malformed,
        }
