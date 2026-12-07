from __future__ import annotations

import json
import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest
from fakes import FakeLLM, chain, make, solo

from gradchain import Agent, Evaluation, Optimizer, Result, Step, forward
from gradchain._state import State
from gradchain.optimizer import _lineage


def test_forward_runs_agents_in_order_and_passes_the_task() -> None:
    llm = FakeLLM()
    trace = forward(chain("x", "y"), "task", llm)

    assert trace.outputs == ("x", "xy")
    assert trace.output == "xy"
    second = llm.prompts("forward")[1]
    assert "<task>\ntask\n</task>" in second
    assert "<previous_stage_output>\nx\n</previous_stage_output>" in second


def test_climbs_to_target_updating_the_most_blamed_agent() -> None:
    llm = FakeLLM(blame={"a": 0.1, "b": 0.9})
    result = make(llm, target=3).optimize(chain(), ["t1", "t2"], steps=10)

    assert result.reached_target
    assert result.kpi == 3
    assert result.initial_kpi == 0
    assert result.improvement == 3
    assert [step.accepted for step in result.steps] == [True, True, True]
    assert [step.parent for step in result.steps] == [None, 0, 1]
    assert all(step.updated == ("b",) for step in result.steps)
    assert result.agents == (Agent("a", "First stage.", ""), Agent("b", "Second stage.", "+++"))
    assert result.instructions == {"a": "", "b": "+++"}
    # Gradients are computed once for every chain that is built on, one call per agent.
    assert llm.count("backward") == 6
    assert result.calls == len(llm.calls)


def test_update_all_changes_every_agent() -> None:
    result = make(FakeLLM(), target=2, update="all").optimize(chain(), ["t"])

    assert len(result.steps) == 1
    assert result.steps[0].updated == ("a", "b")
    assert result.steps[0].expected_delta == 2
    assert [agent.instructions for agent in result.agents] == ["+", "+"]


def test_equal_blame_prefers_the_agent_closest_to_the_kpi() -> None:
    result = make(FakeLLM(), target=1).optimize(chain(), ["t"])

    assert result.steps[0].updated == ("b",)


def test_a_rejected_step_moves_to_the_next_most_blamed_agent() -> None:
    llm = FakeLLM(blame={"a": 0.1, "b": 0.9}, edits={"b": lambda instructions: instructions + "-"})
    result = make(llm, target=1).optimize(chain(), ["t"])

    assert [step.updated for step in result.steps] == [("b",), ("a",)]
    assert [step.accepted for step in result.steps] == [False, True]
    assert [step.lr for step in result.steps] == pytest.approx([0.3, 0.3])
    assert result.instructions == {"a": "+", "b": ""}
    assert llm.count("backward") == 2


def test_the_step_shrinks_once_every_agent_has_had_a_turn() -> None:
    llm = FakeLLM(edit=lambda instructions: instructions + "-")
    optimizer = make(llm, target=5, lr=0.4, lr_decay=0.5, min_lr=0.1)
    result = optimizer.optimize(chain("+"), ["t"], steps=10)

    assert [step.lr for step in result.steps] == pytest.approx([0.4, 0.4, 0.2, 0.2, 0.1, 0.1])
    assert [step.updated for step in result.steps] == [("b",), ("a",)] * 3
    assert not any(step.accepted for step in result.steps)
    assert result.agents == tuple(chain("+"))
    assert result.kpi == result.initial_kpi == 1
    assert not result.reached_target
    assert llm.count("backward") == 2
    assert "rejected and reverted" in llm.prompts("step")[2]


def test_every_kept_chain_starts_from_the_full_step_size() -> None:
    edits = iter(["-", "+", "+"])
    llm = FakeLLM(edit=lambda instructions: instructions + next(edits))
    result = make(llm, lr=0.4, target=2).optimize(solo(), ["t"])

    assert [step.lr for step in result.steps] == pytest.approx([0.4, 0.2, 0.4])
    assert [step.accepted for step in result.steps] == [False, True, True]


def test_minimizes_toward_a_lower_target() -> None:
    llm = FakeLLM(edit=lambda instructions: instructions.replace("+", "-", 1))
    result = make(llm, target=1, maximize=False).optimize(chain("+", "+++"), ["t"])

    assert result.reached_target
    assert result.kpi == 1
    assert len(result.steps) == 3


def test_tolerance_rejects_gains_inside_the_noise() -> None:
    result = make(FakeLLM(), tolerance=1.0).optimize(chain(), ["t"], steps=1)

    assert result.steps[0].delta == 1
    assert not result.steps[0].accepted
    assert result.kpi == 0


def test_stops_when_the_step_budget_runs_out() -> None:
    result = make(FakeLLM()).optimize(chain(), ["t"], steps=2)

    assert len(result.steps) == 2
    assert result.kpi == 2
    assert not result.reached_target


def test_zero_steps_only_measures() -> None:
    llm = FakeLLM()
    result = make(llm).optimize(chain("+"), ["t1", "t2", "t3"], steps=0)

    assert result.steps == ()
    assert result.kpi == result.initial_kpi == 1
    assert llm.count("forward") == 6
    assert llm.count("backward") == 0


def test_starts_at_target_without_taking_steps() -> None:
    result = make(FakeLLM(), target=1).optimize(chain("+"), ["t"])

    assert result.reached_target
    assert result.steps == ()


def test_feedback_flows_backward_through_the_chain(tmp_path: Path) -> None:
    llm = FakeLLM()
    make(llm).optimize(chain(), ["t"], steps=1, checkpoint=tmp_path / "run.json")

    last, first = llm.prompts("backward")
    assert 'name="b" position="2 of 2"' in last
    assert "This is the final agent" in last
    assert "<received>\n\n</received>" in last
    assert 'name="a" position="1 of 2"' in first
    assert "<downstream_feedback>\nmore from b\n</downstream_feedback>" in first
    assert "leave empty" in first
    assert "<received>" not in first
    assert "example 0: 0" in first
    # The first agent reads the raw task, so it has nothing to pass further back.
    gradients = State.load(tmp_path / "run.json").pool[0].gradients
    assert [gradient.upstream for gradient in gradients] == ["", "more from b"]


def test_critic_handles_backward_and_step_calls() -> None:
    llm, critic = FakeLLM(), FakeLLM()
    make(llm, critic=critic).optimize(chain(), ["t"], steps=1)

    assert {kind for kind, _ in llm.calls} == {"forward"}
    assert {kind for kind, _ in critic.calls} == {"backward", "step"}


def test_history_reaches_the_critic_and_the_callback() -> None:
    seen: list[Step] = []
    llm = FakeLLM()
    make(llm, on_step=seen.append, memory=1).optimize(chain(), ["t"], steps=3)

    assert [step.index for step in seen] == [0, 1, 2]
    assert seen[2].kpi_before == 2
    assert seen[2].agents[1].instructions == "+++"
    backward = llm.prompts("backward")
    assert "No earlier steps." in backward[0]
    assert "step 0:" not in backward[-1]
    assert "step 1: b: edited" in backward[-1]


def test_memory_zero_hides_history() -> None:
    llm = FakeLLM()
    make(llm, memory=0).optimize(chain(), ["t"], steps=2)

    assert all("No earlier steps." in prompt for prompt in llm.prompts("backward"))
    assert all("No earlier steps." in prompt for prompt in llm.prompts("step"))


def test_history_follows_one_line_of_descent() -> None:
    def step(index: int, parent: int | None, accepted: bool) -> Step:
        return Step(index, parent, (), (), (), 0.3, 0.0, 0.0, accepted=accepted)

    steps = [
        step(0, None, accepted=True),
        step(1, 0, accepted=False),
        step(2, 0, accepted=True),
        step(3, 2, accepted=False),
        step(4, None, accepted=True),  # another branch from the starting chain
        step(5, None, accepted=False),
    ]

    assert [step.index for step in _lineage(steps, 2)] == [0, 1, 2, 3, 5]
    assert [step.index for step in _lineage(steps, None)] == [5]


def test_unparseable_critic_replies_are_retried() -> None:
    replies = iter(["not json", json.dumps({"instructions_gradient": "add a plus"})] * 2)
    llm = FakeLLM(backward_reply=lambda prompt: next(replies))
    result = make(llm).optimize(chain(), ["t"], steps=1)

    assert result.steps[0].accepted
    assert llm.count("backward") == 4
    assert "unusable" in llm.prompts("backward")[1]


def test_evaluate_measures_without_optimizing() -> None:
    llm = FakeLLM()
    evaluation = make(llm).evaluate(chain("+", "++"), ["t1", "t2"])

    assert evaluation.kpi == 3
    assert evaluation.feedback == "example 0: 3\nexample 1: 3"
    assert evaluation.scores == (3, 3)
    assert llm.count("forward") == 4
    assert llm.count("backward") == 0


def test_evaluate_rejects_empty_inputs() -> None:
    with pytest.raises(ValueError, match="inputs"):
        make(FakeLLM()).evaluate(chain(), [])


def test_non_finite_kpi_is_an_error() -> None:
    optimizer = Optimizer(lambda traces: Evaluation(math.nan), FakeLLM())

    with pytest.raises(ValueError, match="non-finite"):
        optimizer.optimize(chain(), ["t"])


def test_scores_must_cover_every_input() -> None:
    optimizer = Optimizer(lambda traces: Evaluation(1.0, scores=(1.0,)), FakeLLM())

    with pytest.raises(ValueError, match="1 scores for 2 inputs"):
        optimizer.optimize(chain(), ["t1", "t2"])


@pytest.mark.parametrize(
    "options",
    [
        {"lr": 0.0},
        {"lr": 1.5},
        {"lr_decay": 1.0},
        {"min_lr": 0.5},
        {"min_lr": 0.0},
        {"update": "some"},
        {"select": "random"},
        {"screen": -1},
        {"tolerance": -1.0},
        {"repeats": 0},
        {"alpha": 0.0},
        {"alpha": 1.0},
        {"repeats": 2},
        {"memory": -1},
        {"max_workers": 0},
        {"target": math.inf},
    ],
)
def test_rejects_invalid_settings(options: dict[str, Any]) -> None:
    with pytest.raises(ValueError):  # noqa: PT011
        make(FakeLLM(), **options)


@pytest.mark.parametrize(
    ("agents", "inputs", "steps", "message"),
    [
        ([], ["t"], 1, "at least one agent"),
        ([Agent("a", "r"), Agent("a", "r")], ["t"], 1, "unique"),
        (chain(), [], 1, "inputs"),
        (chain(), ["t"], -1, "steps"),
    ],
)
def test_rejects_invalid_runs(
    agents: list[Agent], inputs: list[str], steps: int, message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        make(FakeLLM()).optimize(agents, inputs, steps=steps)


@pytest.mark.parametrize(("name", "role"), [("", "role"), ("a", " ")])
def test_agent_requires_name_and_role(name: str, role: str) -> None:
    with pytest.raises(ValueError):  # noqa: PT011
        Agent(name, role)


def _result(predicted: Sequence[float], measured: Sequence[float | None]) -> Result:
    steps = tuple(
        Step(index, None, (), (), (), 0.3, expected, 0.0, kpi_after=delta)
        for index, (expected, delta) in enumerate(zip(predicted, measured, strict=True))
    )
    return Result((), 0.0, 0.0, steps, reached_target=False, calls=0)


def test_calibration_correlates_predicted_and_measured_changes() -> None:
    assert _result([1, 2, 3], [0.1, 0.2, 0.3]).calibration() == pytest.approx(1.0)
    assert _result([1, 2, 3], [0.3, 0.2, 0.1]).calibration() == pytest.approx(-1.0)


def test_calibration_skips_steps_that_were_screened_out() -> None:
    assert _result([1, 9, 2, 3], [0.1, None, 0.2, 0.3]).calibration() == pytest.approx(1.0)


@pytest.mark.parametrize(
    ("predicted", "measured"),
    [([], []), ([1.0], [1.0]), ([1.0, 1.0], [0.1, 0.2]), ([1.0, 2.0], [0.1, None])],
)
def test_calibration_is_undefined_without_variation(
    predicted: list[float], measured: list[float | None]
) -> None:
    assert _result(predicted, measured).calibration() is None
