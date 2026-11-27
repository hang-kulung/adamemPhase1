from __future__ import annotations

import copy
import json
import tempfile
import unittest
from pathlib import Path

import yaml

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

    def generate(self, prompt, max_new_tokens, temperature):
        self.prompts.append(prompt)
        return GenerationResult(self.responses.pop(0), 0.25)


class Mem1ContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.contract = Mem1Contract.load(CONTRACT_PATH)

    def test_contract_loads_and_rejects_malformed_files(self):
        self.assertEqual(self.contract.data["contract_version"], "v1.1")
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

    def test_input_body_is_shared_by_profiles_and_uses_yaml_order(self):
        values = {"context": "cwd is project", "previous_state": "started"}
        body = self.contract.build_ingest_input(values)
        self.assertEqual(body.splitlines()[0], "<user>Process the new information.</user>")
        self.assertIn('<tools>{"tools":[]}</tools>', body)
        self.assertLess(body.index("<context>"), body.index("<IS>"))
        base_messages = self.contract.build_messages("base_instructed", body)
        tuned_messages = self.contract.build_messages("tuned", body)
        self.assertEqual(base_messages[-1], tuned_messages[-1])
        self.assertNotEqual(base_messages[0]["content"], tuned_messages[0]["content"])
        self.assertEqual(base_messages[0]["role"], "system")
        self.assertEqual(base_messages[-1]["role"], "user")

    def test_input_validation_and_repeatable_tool_results(self):
        with self.assertRaisesRegex(ContractError, "missing required input source"):
            self.contract.build_query_input({})
        body = self.contract.build_query_input({
            "user": "What happened?", "previous_state": "The tool failed.",
            "tool_results": [{"content": [{"type": "text", "text": "error"}], "isError": True}],
        })
        self.assertEqual(body.count("<tool_result>"), 1)
        self.assertNotIn('&lt;', body)  # Values are retained verbatim in the XML-like prompt.
        with self.assertRaisesRegex(ContractError, "missing required field 'isError'"):
            self.contract.build_query_input({
                "user": "Question", "previous_state": "", "tool_results": [{"content": []}],
            })

    def test_base_profile_is_format_only(self):
        text = (PROMPTS_DIR / "instruction_base.md").read_text(encoding="utf-8").lower()
        forbidden = ("remember everything", "keep every fact worth", "retain all facts", "retention boost")
        for phrase in forbidden:
            with self.subTest(phrase=phrase):
                self.assertNotIn(phrase, text)

    def test_benchmark_observation_slots_and_action_visibility(self):
        locomo = MEM1Agent(ScriptedBackend([]), interface="contract_v1_1", contract=self.contract,
                           benchmark="locomo")
        locomo_values = locomo._contract_values(Turn("l1", None, "Caroline said hello", role="ingest"), "ingest")
        locomo_body = self.contract.build_ingest_input(locomo_values)
        self.assertIn("<context>Caroline said hello</context>", locomo_body)

        mab = MEM1Agent(ScriptedBackend([]), interface="contract_v1_1", contract=self.contract,
                        benchmark="memoryagentbench")
        mab_body = self.contract.build_ingest_input(
            mab._contract_values(Turn("m1", None, "Fact chunk", role="ingest"), "ingest"))
        self.assertIn("<context>Fact chunk</context>", mab_body)

        adamem = MEM1Agent(ScriptedBackend([]), interface="contract_v1_1", contract=self.contract,
                           benchmark="adamem")
        tool_values = adamem._contract_values(
            Turn("a1", None, "[turn 4 | tool search] found a result", role="ingest",
                 metadata={"speaker": "tool"}), "ingest")
        tool_body = self.contract.build_ingest_input(tool_values)
        self.assertIn('"isError":false', tool_body)
        self.assertIn("[turn 4 | tool search] found a result", tool_body)
        self.assertNotIn("<tool_call>", tool_body)

        dialogue_values = adamem._contract_values(
            Turn("a2", None, "[turn 5 | user] follow-up", role="ingest",
                 metadata={"speaker": "user"}), "ingest")
        self.assertIn("<context>[turn 5 | user] follow-up</context>",
                      self.contract.build_ingest_input(dialogue_values))

        ama = MEM1Agent(ScriptedBackend([]), interface="contract_v1_1", contract=self.contract,
                        benchmark="ama_bench")
        ama_values = ama._contract_values(
            Turn("ama1", None, "Task: count results\n\nStep 1:\nAction: search\nObservation: 3 rows",
                 role="ingest"), "ingest")
        ama_body = self.contract.build_ingest_input(ama_values)
        self.assertIn("<user>count results</user>", ama_body)
        self.assertIn("Action: search", ama_body)
        self.assertIn('"text":"Step 1:', ama_body)
        self.assertNotIn("<context>", ama_body)

    def test_contract_ingest_query_state_and_profiles(self):
        backend = ScriptedBackend([
            '<IS>City is Toronto.</IS><tool_call>{"name":"lookup","arguments":{}}</tool_call>',
            '<IS>model proposes other state</IS><output>Toronto</output>',
        ])
        agent = MEM1Agent(backend, interface="contract_v1_1", contract=self.contract,
                          prompt_profile="tuned", benchmark="locomo", model_key="mem1_tuned")
        ingest = Turn("i1", None, "I live in Toronto.", role="ingest")
        writes, generation = agent.observe(ingest)
        self.assertEqual(agent.get_state_snapshot()["is_state"], "City is Toronto.")
        self.assertTrue(writes[0].strategy_specific["format_ok"])
        self.assertTrue(writes[0].strategy_specific["stray_tool_call_ingest"])
        self.assertEqual(generation.prompt[0]["role"], "system")
        self.assertEqual(generation.strategy_specific["model_key"], "mem1_tuned")
        self.assertEqual(len(backend.prompts), 1)  # Ingest tool calls are logged, never executed.

        query = Turn("q1", "task", "Where do I live?", role="query")
        context, _ = agent.retrieve(query)
        answer = agent.generate(query, context)
        self.assertEqual(answer.strategy_specific["parsed_output"], "Toronto")
        self.assertTrue(answer.strategy_specific["format_ok"])
        self.assertEqual(agent.get_state_snapshot()["is_state"], "City is Toronto.")

        base_agent = MEM1Agent(ScriptedBackend(["<IS>state</IS><output>ok</output>"]),
                               interface="contract_v1_1", contract=self.contract,
                               prompt_profile="base_instructed", benchmark="locomo")
        base_prompt = base_agent._generate_contract(ingest, "ingest").prompt
        self.assertNotEqual(base_prompt[0]["content"], generation.prompt[0]["content"])
        self.assertEqual(base_prompt[-1]["content"], generation.prompt[-1]["content"])

    def test_contract_query_tool_call_is_failure_without_retry_and_parse_failure_keeps_state(self):
        backend = ScriptedBackend([
            "<IS>saved fact</IS><output>ready</output>",
            '<IS>new state</IS><tool_call>{"name":"x","arguments":{}}</tool_call>',
            "<output>missing state</output>",
        ])
        agent = MEM1Agent(backend, interface="contract_v1_1", contract=self.contract,
                          benchmark="locomo")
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
