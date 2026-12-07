from __future__ import annotations

import pytest

from gradchain import Agent, Score, Trace, per_example, prompts


def test_per_example_averages_scores_and_reports_each_one() -> None:
    def score(task: str, output: str) -> float | Score:
        if task == "hard":
            return Score(0.0, "missed the point")
        return 1.0

    traces = [Trace("easy", ("x",)), Trace("hard", ("y",)), Trace("easy", ("z",))]
    evaluation = per_example(score)(traces)

    assert evaluation.kpi == pytest.approx(2 / 3)
    assert evaluation.feedback.splitlines() == [
        "example 0: 1",
        "example 1: 0 (missed the point)",
        "example 2: 1",
    ]


def test_per_example_accepts_a_custom_aggregate() -> None:
    objective = per_example(lambda task, output: len(output), aggregate=min)

    assert objective([Trace("t", ("abc",)), Trace("t", ("a",))]).kpi == 1


def test_per_example_scores_the_final_output() -> None:
    objective = per_example(lambda task, output: float(output == "last"))

    assert objective([Trace("t", ("first", "last"))]).kpi == 1.0


def test_forward_system_prompt_appends_instructions_to_the_role() -> None:
    assert prompts.forward_system(Agent("a", "Role.")) == "Role."
    assert prompts.forward_system(Agent("a", "Role.", "Be brief.")) == "Role.\n\nBe brief."


def test_first_agent_reads_the_raw_task() -> None:
    assert prompts.forward_prompt("task", None) == "task"


def test_goal_states_direction_and_gap() -> None:
    assert prompts.describe_goal(0.4, 0.6, maximize=True) == (
        "Current KPI: 0.4. Target: 0.6 (higher is better). Gap to target: +0.2."
    )
    assert prompts.describe_goal(3, None, maximize=False) == (
        "Current KPI: 3 (lower is better, no fixed target)."
    )


@pytest.mark.parametrize(
    ("instructions", "lr", "expected"),
    [
        ("", 0.3, "The instructions are empty"),
        ("text", 0.3, "about 30%"),
        ("text", 0.95, "Rewrite as much"),
    ],
)
def test_step_budget_follows_the_learning_rate(instructions: str, lr: float, expected: str) -> None:
    assert expected in prompts.step_budget(instructions, lr)
