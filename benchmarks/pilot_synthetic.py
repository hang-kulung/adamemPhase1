"""
Tiny synthetic sessions for Stage B ("one-session validation") and Stage C
("label-generation dry run") in the plan. Deliberately NOT real LoCoMo data —
this exists purely to validate that the pipeline mechanics work (schema,
agents, logging, evaluation, comparison, labeling) before spending any real
Qwen inference budget. Swap for a real LoCoMo/LongMemEval loader once infra
is validated.
"""
from __future__ import annotations

from schema.task_session import TaskSession, ToolReplayRecord, Turn


def build_pilot_sessions() -> list[TaskSession]:
    sessions = []

    # --- Session 1: factual recall, dense reward -----------------------------
    turns_1 = [
        Turn(
            turn_id="turn_001",
            task_id="task_1",
            observation="My favorite color is blue. Remember that.",
            expected_answer=None,
            metadata={"requirements": "acknowledge the stated preference"},
        ),
        Turn(
            turn_id="turn_002",
            task_id="task_1",
            observation="What is my favorite color?",
            expected_answer="blue",
        ),
    ]
    sessions.append(
        TaskSession(
            session_id="pilot_locomo_001",
            benchmark="locomo_mini",
            task_type="factual_recall",
            reward_type="dense",
            turns=turns_1,
        )
    )

    # --- Session 2: tool use, sparse reward -----------------------------------
    turns_2 = [
        Turn(
            turn_id="turn_001",
            task_id="task_1",
            observation="Look up the weather in Kathmandu using the weather tool.",
            available_tool_calls=["tool_call_001"],
            metadata={"requirements": "correctly reports the recorded weather"},
        ),
        Turn(
            turn_id="turn_002",
            task_id="task_1",
            observation="Based on that, should I bring an umbrella?",
            metadata={"requirements": "gives advice consistent with the earlier weather lookup"},
        ),
    ]
    sessions.append(
        TaskSession(
            session_id="pilot_toolsandbox_001",
            benchmark="locomo_mini",
            task_type="tool_use",
            reward_type="sparse",
            turns=turns_2,
            tool_replays={
                "tool_call_001": ToolReplayRecord(
                    tool_call_id="tool_call_001",
                    tool_name="get_weather",
                    arguments={"city": "Kathmandu"},
                    recorded_output={"condition": "light rain", "temp_c": 22},
                )
            },
        )
    )

    # --- Session 3: planning, implicit reward ---------------------------------
    turns_3 = [
        Turn(
            turn_id="turn_001",
            task_id="task_1",
            observation="I need to plan a 3-day trip to Pokhara. First, suggest a rough itinerary.",
            metadata={"requirements": "a coherent 3-day plan"},
        ),
        Turn(
            turn_id="turn_002",
            task_id="task_1",
            observation="Now adjust day 2 to include a hike.",
            metadata={"requirements": "revised plan incorporating a hike on day 2, consistent with day 1/3"},
        ),
    ]
    sessions.append(
        TaskSession(
            session_id="pilot_agentbench_001",
            benchmark="locomo_mini",
            task_type="planning",
            reward_type="implicit",
            turns=turns_3,
        )
    )

     # --- Session 1: factual recall, dense reward -----------------------------
    turns_4 = [
        Turn(
            turn_id="turn_004",
            task_id="task_1",
            observation="My name is John. Remember that.",
            expected_answer=None,
            metadata={"requirements": "acknowledge the stated preference"},
        ),
        Turn(
            turn_id="turn_005",
            task_id="task_1",
            observation="What is my name?",
            expected_answer="John",
        ),
    ]
    sessions.append(
        TaskSession(
            session_id="pilot_locomo_002",
            benchmark="locomo_mini",
            task_type="factual_recall",
            reward_type="dense",
            turns=turns_4,
        )
    )

    return sessions
