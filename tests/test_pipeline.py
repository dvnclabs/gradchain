"""Optimizing a pipeline the caller already has, in place of the built-in chain."""

from __future__ import annotations

from collections.abc import Mapping

import pytest
from fakes import FakeLLM, chain, pluses, solo

from gradchain import Optimizer, per_example


def two_stage(instructions: Mapping[str, str], task: str) -> list[str]:
    first = instructions["a"]
    return [first, first + instructions["b"]]


def test_optimizes_an_existing_pipeline() -> None:
    critic = FakeLLM()
    optimizer = Optimizer(per_example(pluses), critic, pipeline=two_stage, target=2)
    result = optimizer.optimize(chain(), ["t1", "t2"])

    assert result.kpi == 2
    assert result.instructions == {"a": "", "b": "++"}
    assert critic.count("forward") == 0
    # The critic still sees what every stage received and produced.
    final_stage, first_stage = critic.prompts("backward")[-2:]
    assert "<received>\n\n</received>\n<output>\n+\n</output>" in final_stage
    assert "<output>\n\n</output>" in first_stage


def test_evaluate_runs_the_pipeline() -> None:
    optimizer = Optimizer(per_example(pluses), FakeLLM(), pipeline=two_stage)

    assert optimizer.evaluate(chain("+", "+"), ["t"]).kpi == 2


def test_a_one_agent_pipeline_may_return_a_string() -> None:
    optimizer = Optimizer(
        per_example(pluses),
        FakeLLM(),
        pipeline=lambda instructions, task: instructions["a"],
        target=1,
    )

    assert optimizer.optimize(solo(), ["t"]).instructions == {"a": "+"}


def test_a_pipeline_must_return_one_output_per_agent() -> None:
    optimizer = Optimizer(per_example(pluses), FakeLLM(), pipeline=lambda instructions, task: "x")

    with pytest.raises(ValueError, match="1 outputs for 2 agents"):
        optimizer.optimize(chain(), ["t"])


def test_a_pipeline_run_counts_as_one_call() -> None:
    critic = FakeLLM()
    optimizer = Optimizer(per_example(pluses), critic, pipeline=two_stage)
    result = optimizer.optimize(chain(), ["t1", "t2", "t3"], steps=1)

    # Two measurements of three inputs, plus the critic's own calls.
    assert result.calls == 2 * 3 + len(critic.calls)
