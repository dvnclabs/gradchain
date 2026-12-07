"""Which chain a step builds on, and which candidates get a full measurement."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import pytest
from fakes import FakeLLM, mentions, solo

from gradchain import Evaluation, Optimizer, Result, per_example


def run(edits: Iterable[str], inputs: list[str], *, start: str = "", **options: Any) -> Result:
    """Optimize a one-agent chain whose rewrites are scripted, scored by ``mentions``."""
    script = iter(edits)
    llm = FakeLLM(edit=lambda instructions: next(script))
    optimizer = Optimizer(per_example(mentions), llm, **options)
    return optimizer.optimize(solo(start), inputs, steps=len(list(edits)))


# "x" wins on the first input and "yy" on the second, so neither chain beats the other.
TRADE_OFF = ["x", "yy", "yyy"]


def test_best_always_builds_on_the_chain_with_the_best_kpi() -> None:
    result = run(TRADE_OFF, ["x", "y"], select="best")

    assert [step.accepted for step in result.steps] == [True, True, True]
    assert [step.parent for step in result.steps] == [None, 0, 1]


def test_pareto_also_builds_on_chains_that_win_on_some_inputs() -> None:
    parents = {run(TRADE_OFF, ["x", "y"], seed=seed).steps[2].parent for seed in range(10)}

    assert parents == {0, 1}


def test_the_same_seed_makes_the_same_picks() -> None:
    first, second = (run(TRADE_OFF, ["x", "y"], seed=3) for _ in range(2))

    assert first.steps == second.steps


def test_a_dominated_chain_is_never_built_on() -> None:
    # "xy" matches or beats "x" on both inputs, so only "xy" is left to build on.
    for seed in range(10):
        result = run(["x", "xy", "xyy"], ["x", "y"], seed=seed)

        assert [step.parent for step in result.steps] == [None, 0, 1]


def test_the_result_is_the_chain_with_the_best_kpi() -> None:
    result = run(TRADE_OFF, ["x", "y"])

    assert result.instructions == {"a": "yyy"}
    assert result.kpi == 1.5


def test_a_chain_with_no_step_size_left_is_skipped_and_the_run_ends() -> None:
    # One step size only, so every chain gets a single step.
    result = run(["x", "yy", "y", "unused"], ["x", "y"], lr=0.4, min_lr=0.4)

    # Step 2 must start from the chain of step 1: the chain of step 0 has used its step.
    assert [step.parent for step in result.steps] == [None, 0, 1]
    assert [step.accepted for step in result.steps] == [True, True, False]


def test_screening_drops_a_candidate_that_does_not_help_the_hardest_input() -> None:
    script = iter(["xyy", "xyz"])
    llm = FakeLLM(edit=lambda instructions: next(script))
    optimizer = Optimizer(per_example(mentions), llm, screen=1)
    result = optimizer.optimize(solo("xy"), ["x", "y", "z"], steps=2)

    screened, kept = result.steps
    assert (screened.kpi_after, screened.delta, screened.accepted) == (None, None, False)
    assert (kept.kpi_after, kept.accepted) == (1.0, True)
    # Three inputs at the start, one for the dropped candidate, one plus three for the kept one.
    assert llm.count("forward") == 3 + 1 + (1 + 3)
    assert "no gain on the hardest inputs" in llm.prompts("step")[1]


def test_screening_follows_the_direction_of_the_kpi() -> None:
    script = iter(["xxyy", "xy"])
    llm = FakeLLM(edit=lambda instructions: next(script))
    optimizer = Optimizer(per_example(mentions), llm, screen=1, maximize=False)
    result = optimizer.optimize(solo("xxy"), ["x", "y"], steps=2)

    # The worst input is "x", which scores highest. Only the second candidate lowers it.
    assert [step.kpi_after for step in result.steps] == [None, 1.0]
    assert result.instructions == {"a": "xy"}


def test_screening_needs_per_input_scores() -> None:
    optimizer = Optimizer(lambda traces: Evaluation(1.0), FakeLLM(), screen=1)

    with pytest.raises(ValueError, match="per-input scores"):
        optimizer.optimize(solo(), ["x", "y"])


def test_screening_must_leave_inputs_unscreened() -> None:
    optimizer = Optimizer(per_example(mentions), FakeLLM(), screen=2)

    with pytest.raises(ValueError, match="screen"):
        optimizer.optimize(solo(), ["x", "y"])
