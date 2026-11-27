from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import yaml

from llm.model_registry import (ModelRegistryError, attach_model_registry_metadata,
                                build_model_routing, load_model_registry)
from llm.qwen_wrapper import MockBackend


ROOT = Path(__file__).resolve().parents[1]


class KeyedMockBackend(MockBackend):
    def __init__(self, model_key: str):
        self.model_key = model_key


class ModelRegistryTests(unittest.TestCase):
    def _registry(self, *, mem1_key="mem1_tuned"):
        content = yaml.safe_load((ROOT / "configs" / "mem1_models.yaml").read_text(encoding="utf-8"))
        content["agents"]["mem1"] = mem1_key
        with tempfile.TemporaryDirectory() as directory:
            models_path = Path(directory) / "models.yaml"
            models_path.write_text(yaml.safe_dump(content, sort_keys=False), encoding="utf-8")
            config = {"models_file": str(models_path),
                      "model": {"generation_backend": "mock"},
                      "strategies": ["rag", "episodic", "mem1"]}
            registry = load_model_registry(config, ROOT)
            return content, config, registry

    def test_routes_agents_hidden_states_and_judge_from_registry(self):
        _, config, registry = self._registry()
        routing = build_model_routing(
            config, ROOT, registry,
            backend_factory=lambda key, entry, base, force_mock: KeyedMockBackend(key))
        self.assertIs(routing.for_agent("rag"), routing.for_role("hidden_states"))
        self.assertIs(routing.for_agent("episodic"), routing.for_role("judge"))
        self.assertIsNot(routing.for_agent("mem1"), routing.for_role("hidden_states"))
        self.assertEqual(routing.for_agent("mem1").model_key, "mem1_tuned")
        self.assertEqual(registry.metadata["agent_model_keys"]["mem1"], "mem1_tuned")

    def test_changing_only_mem1_registry_key_routes_mem1_to_base(self):
        _, config, registry = self._registry(mem1_key="base")
        routing = build_model_routing(
            config, ROOT, registry,
            backend_factory=lambda key, entry, base, force_mock: KeyedMockBackend(key))
        self.assertIs(routing.for_agent("mem1"), routing.for_role("hidden_states"))
        self.assertIs(routing.for_agent("rag"), routing.for_role("hidden_states"))
        self.assertEqual(routing.for_agent("mem1").model_key, "base")

    def test_model_and_prompt_file_hashes_are_attached_to_run_config(self):
        _, config, registry = self._registry()
        attach_model_registry_metadata(config, registry)
        metadata = config["_model_registry"]
        self.assertEqual(metadata["mem1_interface"], "contract_v1_1")
        self.assertEqual(metadata["mem1_prompt_profile"], "tuned")
        self.assertIn("models_file_sha256", metadata)
        self.assertEqual(metadata["model_artifacts"]["mem1_tuned"]["checkpoint_sha256"], None)
        self.assertEqual(metadata["model_artifacts"]["mem1_tuned"]["model_id_or_path"],
                         "REPLACE_WITH_MEM1_TUNED_ADAPTER_PATH_OR_HF_ID")
        self.assertEqual(metadata["models_file_content"]["models"]["base"]["hf_name"],
                         "Qwen/Qwen2.5-7B")
        self.assertIn("contract_file", metadata["referenced_files"])
        self.assertIn("prompt:tuned", metadata["referenced_files"])
        self.assertIn("prompt:base_instructed", metadata["referenced_files"])

    def test_legacy_config_keeps_one_shared_backend(self):
        config = {"model": {"generation_backend": "mock"},
                  "strategies": ["rag", "episodic", "mem1"]}
        routing = build_model_routing(config, ROOT)
        self.assertIs(routing.for_agent("rag"), routing.for_agent("episodic"))
        self.assertIs(routing.for_agent("mem1"), routing.for_role("hidden_states"))
        self.assertIs(routing.for_role("judge"), routing.for_role("hidden_states"))
        self.assertIsNone(routing.metadata)

    def test_registry_rejects_unknown_routes(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "models.yaml"
            content = yaml.safe_load((ROOT / "configs" / "mem1_models.yaml").read_text())
            content["agents"]["mem1"] = "missing"
            path.write_text(yaml.safe_dump(content), encoding="utf-8")
            with self.assertRaisesRegex(ModelRegistryError, "unknown model key"):
                load_model_registry({"models_file": str(path)}, ROOT)

    def test_real_registry_refuses_tuned_placeholder_before_loading_base(self):
        _, config, registry = self._registry()
        config["model"]["generation_backend"] = "transformers"
        with self.assertRaisesRegex(ModelRegistryError, "still a placeholder"):
            build_model_routing(config, ROOT, registry)


if __name__ == "__main__":
    unittest.main()
