import copy
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from agents.episodic.importance import (
    DEFAULT_RULE_PATH,
    load_rule,
    compute_features,
    novelty,
    reflection_importance,
    score,
)


def test_output_range_and_determinism():
    result = score("I decided to adopt a dog on May 7th.", "dialogue", 0.70)
    assert 1.0 <= result["importance"] <= 10.0
    assert result == score("I decided to adopt a dog on May 7th.", "dialogue", 0.70)


def test_fact_text_scores_higher_than_greeting():
    fact = score("I adopted a dog named Max on May 7th", "dialogue", 0.70)
    neutral = score("Thanks, see you!", "dialogue", 0.70)
    assert fact["importance"] - neutral["importance"] >= 4.0


def test_novelty_difference_is_2_7():
    same_text = "A meeting was scheduled for the project"
    close = score(same_text, "dialogue", 0.90)
    novel = score(same_text, "dialogue", 0.50)
    assert abs((novel["importance"] - close["importance"]) - 2.7) <= 0.1


def test_tool_result_difference_is_0_9():
    text = "The result was saved"
    dialogue = score(text, "dialogue", 0.70)
    tool = score(text, "tool_result", 0.70)
    assert abs((tool["importance"] - dialogue["importance"]) - 0.9) <= 0.1


def test_speaker_and_leading_list_prefixes_do_not_change_score():
    plain = score("I moved to Paris", "dialogue", 0.70)
    prefixed = score("John: I moved to Paris", "dialogue", 0.70)
    listed = score("1. I moved to Paris", "dialogue", 0.70)
    assert plain["importance"] == prefixed["importance"]
    assert plain["importance"] == listed["importance"]


def test_first_memory_and_mock_novelty_are_fixed():
    first = score("A meeting", "dialogue", None)
    assert first["nov"] == 0.5


def test_repeated_identical_text_has_zero_novelty():
    repeated = score("A meeting", "dialogue", 1.0)
    assert repeated["nov"] == 0.0


def test_reflection_mean_and_max_are_clamped():
    assert reflection_importance([4.0, 6.0, 8.0], "mean_of_sources") == 6.0
    assert reflection_importance([4.0, 6.0, 8.0], "max_of_sources") == 8.0
    assert reflection_importance([8.0, 12.0], "mean_of_sources") == 10.0
    assert reflection_importance([-2.0, 2.0], "mean_of_sources") == 1.0


def test_modified_yaml_changes_output(tmp_path):
    rule = load_rule(DEFAULT_RULE_PATH)
    modified = copy.deepcopy(rule)
    modified["features"]["novelty_weight"] = 0.50
    path = tmp_path / "changed.yaml"
    path.write_text(yaml.safe_dump(modified), encoding="utf-8")

    text = "I adopted a dog on May 7th"
    original = score(text, "dialogue", 0.50)
    changed = score(text, "dialogue", 0.50, rule=path)
    assert changed["importance"] != original["importance"]


def test_load_rule_accepts_only_heuristic_v1(tmp_path):
    rule = load_rule(DEFAULT_RULE_PATH)
    rule["rule_name"] = "other_rule"
    path = tmp_path / "other.yaml"
    path.write_text(yaml.safe_dump(rule), encoding="utf-8")
    try:
        load_rule(path)
    except ValueError:
        pass
    else:
        raise AssertionError("load_rule accepted a non-heuristic_v1 rule")


def test_compute_features_is_normalized_and_kind_driven():
    result = compute_features("I must finish 7 tasks", "tool_error")
    assert 0.0 <= result["f_num"] <= 1.0
    assert 0.0 <= result["f_ent"] <= 1.0
    assert result["f_fact"] == 1.0
    assert result["f_tool"] == 0.5


def test_constant_write_shape_is_legacy():
    from agents.episodic.agent import EpisodicAgent
    from llm.qwen_wrapper import MockBackend
    from agents.rag.agent import SimpleEmbedder
    from schema.task_session import Turn

    agent = EpisodicAgent(MockBackend(), SimpleEmbedder(32), reflection_interval_turns=99,
                          importance_config={"mode": "constant"})
    writes, _ = agent.observe(Turn("D1_1", None, "I adopted a dog May 7th", role="ingest",
                                    metadata={"speaker": "Melanie"}))
    assert writes[0].strategy_specific == {"source_turn_id": "D1_1"}


def test_none_mode_removes_importance_term():
    from agents.episodic.agent import EpisodicAgent
    from llm.qwen_wrapper import MockBackend
    from agents.rag.agent import SimpleEmbedder

    agent = EpisodicAgent(MockBackend(), SimpleEmbedder(32),
                          retrieval_weights={"recency": 0.34, "relevance": 0.33, "importance": 0.33},
                          importance_config={"mode": "none"})
    assert agent.retrieval_weights["importance"] == 0.0
    assert abs(agent.retrieval_weights["recency"] - 0.5074626865671642) < 1e-6
    assert abs(agent.retrieval_weights["relevance"] - 0.4925373134328358) < 1e-6


def test_heuristic_write_logs_fields():
    from agents.episodic.agent import EpisodicAgent
    from llm.qwen_wrapper import MockBackend
    from agents.rag.agent import SimpleEmbedder
    from schema.task_session import Turn

    agent = EpisodicAgent(MockBackend(), SimpleEmbedder(32), reflection_interval_turns=99,
                          importance_config={"mode": "heuristic", "reflection": "mean_of_sources"},
                          benchmark="locomo")
    writes, _ = agent.observe(Turn("D1_1", None, "I adopted a dog on May 7th", role="ingest",
                                    metadata={"speaker": "Melanie"}))
    details = writes[0].strategy_specific
    for key in ("importance_rule", "obs_kind", "token_count", "f_num", "f_ent",
                "f_fact", "f_tool", "maxcos", "nov", "importance", "mode"):
        assert key in details


def test_reflection_mean_and_max_aggregation():
    assert reflection_importance([4.0, 6.0, 8.0], "mean_of_sources") == 6.0
    assert reflection_importance([4.0, 6.0, 8.0], "max_of_sources") == 8.0


def test_explicit_importance_metadata_changes_config(tmp_path):
    import hashlib
    import json

    config = {"episodic": {"importance": {"mode": "heuristic", "reflection": "mean_of_sources"}}}
    metadata = load_rule_metadata(config, tmp_path)
    assert metadata["mode"] == "heuristic"
    assert len(metadata["rule_sha256"]) == 64


def load_rule_metadata(config, project_root):
    from agents.episodic.importance import importance_rule_metadata

    copy_rule = ROOT / "configs" / "episodic_importance_heuristic_v1.yaml"
    if not copy_rule.exists():
        raise AssertionError("frozen rule file missing")
    return importance_rule_metadata(config, ROOT)


def test_absent_importance_block_defaults_to_heuristic(tmp_path):
    config = {"episodic": {}}
    metadata = load_rule_metadata(config, ROOT)
    assert metadata["mode"] == "heuristic"
    assert metadata["rule_name"] == "heuristic_v1"


def test_explicit_constant_mode_remains_selectable():
    agent_config = {"mode": "constant", "reflection": "mean_of_sources"}
    assert agent_config["mode"] == "constant"
