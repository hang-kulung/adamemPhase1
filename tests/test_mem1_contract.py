from __future__ import annotations

import copy
import json
import sys
import tempfile
import unittest
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # allow `python tests/test_mem1_contract.py`

from agents.mem1.contract import ContractError, Mem1Contract
from agents.mem1.agent import MEM1Agent
from llm.qwen_wrapper import GenerationResult, MockBackend
from schema.task_session import Turn


ROOT = Path(__file__).resolve().parents[1]
CONTRACT_PATH = ROOT / "configs" / "mem1_contract.yaml"
PROMPTS_DIR = ROOT / "agents" / "mem1" / "prompts"


class ScriptedBackend(MockBackend):
    def __init__(self, responses):
        self.responses = list(responses)
        self.prompts = []

    def generate(self, prompt, max_new_tokens, temperature, stop=None):
        self.prompts.append(prompt)
        return GenerationResult(self.responses.pop(0), 0.25)


class Mem1ContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.contract = Mem1Contract.load(CONTRACT_PATH)

    def test_contract_loads_and_rejects_malformed_files(self):
        self.assertEqual(self.contract.data["contract_version"], "v1.3")
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "bad.yaml"
            path.write_text("input_tags: [\n", encoding="utf-8")
            with self.assertRaises(ContractError):
                Mem1Contract.load(path)
            path.write_text("[]\n", encoding="utf-8")
            with self.assertRaises(ContractError):
                Mem1Contract.load(path)
            malformed = copy.deepcopy(self.contract.data)
            malformed["input_tags"].append(copy.deepcopy(malformed["input_tags"][0]))
            path.write_text(yaml.safe_dump(malformed), encoding="utf-8")
            with self.assertRaisesRegex(ContractError, "duplicate input tag"):
                Mem1Contract.load(path)

    def test_fixture_examples_validate(self):
        fixture_path = ROOT / "tests" / "fixtures" / "mem1_contract_outputs.jsonl"
        for line in fixture_path.read_text(encoding="utf-8").splitlines():
            fixture = json.loads(line)
            result = self.contract.validate(fixture["continuation"])
            self.assertEqual(result["format_ok"], fixture["format_ok"], fixture["name"])
            self.assertEqual(result["lenient_ok"], fixture["lenient_ok"], fixture["name"])

    def test_missing_duplicate_or_empty_state(self):
        for text in (
            "<output>Done.</output>",
            "<IS>one</IS><IS>two</IS><output>Done.</output>",
            "<IS>   </IS><output>Done.</output>",
        ):
            with self.subTest(text=text):
                result = self.contract.validate(text)
                self.assertFalse(result["format_ok"])
        self.assertTrue(self.contract.validate("<IS>kept</IS><output>Done")["lenient_ok"])

    def test_alternatives_are_exclusive_and_tool_json_is_validated(self):
        cases = (
            "<IS>state</IS><tool_call>{\"name\":\"x\",\"arguments\":{}}</tool_call>"
            "<output>also answer</output>",
            "<IS>state</IS><tool_call>{not json}</tool_call>",
            "<IS>state</IS><tool_call>{\"name\":3,\"arguments\":[]}</tool_call>",
        )
        for text in cases:
            with self.subTest(text=text):
                self.assertFalse(self.contract.validate(text)["format_ok"])

    def test_forbidden_nested_and_wrong_order_sections_fail_strict_validation(self):
        cases = (
            "<IS>state</IS><context>generated context</context><output>Done</output>",
            "<IS>state</IS><output>Done <IS>nested</IS></output>",
            "<output>Done</output><IS>state</IS>",
        )
        for text in cases:
            with self.subTest(text=text):
                self.assertFalse(self.contract.validate(text)["format_ok"])
        self.assertFalse(self.contract.validate(
            "<IS>state</IS><tool_result>{\"content\":[],\"isError\":false}</tool_result>"
        )["format_ok"])

    def test_whitespace_and_newline_variants_are_allowed(self):
        text = " \n<IS>state\nline 2</IS> \n \t<output>Done.</output> \n"
        result = self.contract.validate(text)
        self.assertTrue(result["format_ok"])
        self.assertEqual(result["parsed_is"], "state\nline 2")

    def test_renaming_output_state_tag_changes_parser_without_code_changes(self):
        changed = copy.deepcopy(self.contract.data)
        changed["output_tags"]["state_tag"] = "WORKING_MEMORY"
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "contract.yaml"
            path.write_text(yaml.safe_dump(changed), encoding="utf-8")
            contract = Mem1Contract.load(path, prompts_dir=PROMPTS_DIR)
            self.assertTrue(contract.validate(
                "<WORKING_MEMORY>facts</WORKING_MEMORY><output>Done</output>"
            )["format_ok"])
            self.assertFalse(contract.validate("<IS>facts</IS><output>Done</output>")["format_ok"])

    def test_render_uses_the_sft_training_layout(self):
        system = self.contract.system_prompt()
        first = self.contract.render({"user": "Hi", "previous_state": ""}, mode="query")
        self.assertEqual(first, (
            f"<system>\n{system}\n</system>\n\n<user>\nHi\n</user>\n\n"
            '<tools>\n{"tools":[]}\n</tools>\n\n<context>\n{}\n</context>\n\n<IS>\n\n</IS>'))
        call = '<tool_call>{"name":"t","arguments":{}}</tool_call>'
        result = {"content": [{"type": "text", "text": "é r"}], "isError": False}
        continuation = self.contract.render(
            {"user": "Hi", "previous_state": "s", "tool_results": [result]}, mode="query",
            previous_tool_call=call)
        # Four newlines before the re-sent call, compact non-ASCII JSON, no trailing newline.
        self.assertTrue(continuation.endswith(
            '<IS>\ns\n</IS>\n\n\n\n' + call + '\n\n<tool_result>\n'
            '{"content":[{"type":"text","text":"é r"}],"isError":false}\n</tool_result>'))
        with self.assertRaisesRegex(ContractError, "needs at least one tool result"):
            self.contract.render({"user": "Hi"}, mode="query", previous_tool_call=call)

    def test_input_validation_and_repeatable_tool_results(self):
        with self.assertRaisesRegex(ContractError, "missing required input source"):
            self.contract.render({}, mode="query")
        body = self.contract.render({
            "user": "What happened?", "previous_state": "The tool failed.",
            "tool_results": [{"content": [{"type": "text", "text": "error"}], "isError": True}],
        }, mode="query")
        self.assertEqual(body.count("<tool_result>"), 1)
        self.assertNotIn('&lt;', body)  # Values are retained verbatim in the XML-like prompt.
        with self.assertRaisesRegex(ContractError, "missing required field 'isError'"):
            self.contract.render({"user": "Question", "previous_state": "",
                                  "tool_results": [{"content": []}]}, mode="query")

    def test_system_prompt_is_the_sft_prompt_and_edits_are_refused(self):
        self.assertTrue(self.contract.system_prompt().startswith(
            "You are a tool-using agent. Follow this protocol exactly."))
        self.assertNotIn("`", self.contract.system_prompt())
        with tempfile.TemporaryDirectory() as directory:
            prompts = Path(directory)
            for f in PROMPTS_DIR.iterdir():
                (prompts / f.name).write_text(f.read_text(encoding="utf-8"), encoding="utf-8")
            (prompts / "instruction_tuned.md").write_text("Remember everything.\n", encoding="utf-8")
            with self.assertRaisesRegex(ContractError, "changed"):
                Mem1Contract.load(CONTRACT_PATH, prompts_dir=prompts).system_prompt()

    def test_ingest_observation_is_a_host_executed_read(self):
        agent = MEM1Agent(ScriptedBackend([]), contract=self.contract, benchmark="locomo")
        agent._is_state = "Known: Caroline."
        values, call = agent._ingest_values(Turn("l1", None, "Caroline said hello", role="ingest"))
        text = self.contract.render(values, mode="ingest", previous_tool_call=call)
        self.assertIn("<user>\nRemember the facts in this conversation; you will be asked questions "
                      "about it later.\n</user>", text)
        self.assertIn('"name":"read_observation"', text.split("</tools>")[0])
        self.assertIn("<context>\n{}\n</context>", text)
        self.assertIn('</IS>\n\n\n\n<tool_call>{"name":"read_observation","arguments":{}}</tool_call>', text)
        self.assertTrue(text.endswith('{"content":[{"type":"text","text":"Caroline said hello"}],'
                                      '"isError":false}\n</tool_result>'))

        ama = MEM1Agent(ScriptedBackend([]), contract=self.contract, benchmark="ama_bench")
        values, call = ama._ingest_values(
            Turn("ama1", None, "Task: count results\n\nStep 1:\nAction: search\nObservation: 3 rows",
                 role="ingest"))
        text = self.contract.render(values, mode="ingest", previous_tool_call=call)
        # Same fixed <user> text on every benchmark; AMA's task line stays in the observation.
        self.assertIn("<user>\nRemember the facts in this conversation;", text)
        self.assertIn('"text":"Task: count results\\n\\nStep 1:\\nAction: search', text)

    def test_benchmark_rule_follows_the_sft_prompt_in_the_system_block(self):
        rule = "If facts conflict, use the newest fact."
        backend = ScriptedBackend(['<IS>s</IS><output>x</output>'] * 2)
        agent = MEM1Agent(backend, contract=self.contract, benchmark="memoryagentbench")
        agent.observe(Turn("c1", None, "1. A is B.", role="ingest", metadata={"benchmark_rule": rule}))
        agent.generate(Turn("q1", "t", "What is A?", role="query", metadata={"benchmark_rule": rule}), "")
        for prompt in backend.prompts:
            system = prompt.split("</system>", 1)[0]
            self.assertTrue(system.endswith(self.contract.system_prompt() + "\n\n" + rule + "\n"))
            self.assertNotIn(rule, prompt.split("</system>", 1)[1])
        plain = self.contract.render({"user": "q"}, mode="query")
        self.assertTrue(plain.startswith("<system>\n" + self.contract.system_prompt() + "\n</system>"))

    def test_contract_ingest_query_state(self):
        backend = ScriptedBackend([
            '<IS>City is Toronto.</IS><tool_call>{"name":"read_observation","arguments":{}}</tool_call>',
            '<IS>model proposes other state</IS><output>Toronto</output>',
        ])
        agent = MEM1Agent(backend, contract=self.contract, benchmark="locomo", model_key="mem1_tuned")
        ingest = Turn("i1", None, "I live in Toronto.", role="ingest")
        writes, generation = agent.observe(ingest)
        self.assertEqual(agent.get_state_snapshot()["is_state"], "City is Toronto.")
        self.assertTrue(writes[0].strategy_specific["format_ok"])
        self.assertTrue(writes[0].strategy_specific["stray_tool_call_ingest"])
        self.assertTrue(generation.prompt.startswith("<system>\nYou are a tool-using agent."))
        self.assertEqual(generation.strategy_specific["model_key"], "mem1_tuned")
        self.assertEqual(len(backend.prompts), 1)  # Ingest tool calls are logged, never executed.

        query = Turn("q1", "task", "Where do I live?", role="query")
        context, _ = agent.retrieve(query)
        answer = agent.generate(query, context)
        self.assertIn("<user>\nWhere do I live?\n</user>", answer.prompt)
        self.assertIn("<IS>\nCity is Toronto.\n</IS>", answer.prompt)
        self.assertTrue(answer.prompt.endswith("</IS>"))
        self.assertEqual(answer.strategy_specific["parsed_output"], "Toronto")
        self.assertTrue(answer.strategy_specific["format_ok"])
        self.assertEqual(agent.get_state_snapshot()["is_state"], "City is Toronto.")

    def test_contract_query_tool_call_is_failure_without_retry_and_parse_failure_keeps_state(self):
        backend = ScriptedBackend([
            "<IS>saved fact</IS><output>ready</output>",
            '<IS>new state</IS><tool_call>{"name":"x","arguments":{}}</tool_call>',
            "<output>missing state</output>",
        ])
        agent = MEM1Agent(backend, contract=self.contract, benchmark="locomo")
        agent.observe(Turn("i1", None, "fact", role="ingest"))
        before = agent.get_state_snapshot()["is_state"]
        query = Turn("q1", "task", "question", role="query")
        result = agent.generate(query, before)
        self.assertFalse(result.strategy_specific["format_ok"])
        self.assertTrue(result.strategy_specific["tool_call_at_query"])
        self.assertFalse(result.strategy_specific["retry_used"])
        self.assertEqual(len(backend.prompts), 2)
        self.assertEqual(agent.get_state_snapshot()["is_state"], before)

        writes, _ = agent.observe(Turn("i2", None, "new observation", role="ingest"))
        self.assertFalse(writes[0].strategy_specific["format_ok"])
        self.assertFalse(writes[0].strategy_specific["state_updated"])
        self.assertEqual(agent.get_state_snapshot()["is_state"], before)


if __name__ == "__main__":
    unittest.main()
