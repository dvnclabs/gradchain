"""Repeated measurements, and the significance test a step has to pass."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from pathlib import Path

import pytest
from fakes import FakeLLM, solo

from gradchain import Evaluation, Objective, Optimizer, Score, Trace, per_example
from gradchain._state import State


def scripted(kpis: Iterable[float]) -> Objective:
    """An objective that returns the given KPIs, one per measurement."""
    script = iter(kpis)

    def objective(traces: Sequence[Trace]) -> Evaluation:
        kpi = next(script)
        return Evaluation(kpi, f"measured {kpi}")

    return objective


def test_a_step_is_kept_only_when_the_gain_is_significant() -> None:
    llm = FakeLLM()
    objective = scripted([1, 2, 3, 2, 3, 10, 4, 5, 6])
    result = Optimizer(objective, llm, repeats=3).optimize(solo(), ["t1", "t2"], steps=2)

    lucky, solid = result.steps
    assert lucky.kpi_after == solid.kpi_after == 5
    # A mean of 5 against 2, but one outlier carries it: five of twenty regroupings do as well.
    assert lucky.p_value == pytest.approx(0.25)
    assert not lucky.accepted
    # Every measurement beats every earlier one: only one regrouping in twenty does as well.
    assert solid.p_value == pytest.approx(0.05)
    assert solid.accepted
    assert result.initial_kpi == 2
    assert result.kpi == 5
    assert llm.count("forward") == 3 * 2 * 3
    assert "measured +3 (p=0.25)" in llm.prompts("step")[1]


def test_the_critic_reads_the_measurement_with_the_median_kpi() -> None:
    llm = FakeLLM()
    Optimizer(scripted([3, 1, 2, 9, 9, 9]), llm, repeats=3).optimize(solo(), ["t"], steps=1)

    assert "Current KPI: 2 " in llm.prompts("backward")[0]
    assert "<kpi_feedback>\nmeasured 2\n</kpi_feedback>" in llm.prompts("backward")[0]


def test_minimizing_tests_for_a_significant_drop() -> None:
    objective = scripted([4, 5, 6, 1, 2, 3])
    optimizer = Optimizer(objective, FakeLLM(), repeats=3, maximize=False)
    result = optimizer.optimize(solo(), ["t"], steps=1)

    assert result.steps[0].p_value == pytest.approx(0.05)
    assert result.kpi == 2


def test_alpha_sets_how_much_evidence_a_step_needs() -> None:
    objective = scripted([1, 2, 3, 2, 3, 10])
    optimizer = Optimizer(objective, FakeLLM(), repeats=3, alpha=0.3)

    assert optimizer.optimize(solo(), ["t"], steps=1).steps[0].accepted


def test_a_single_measurement_has_no_p_value() -> None:
    result = Optimizer(scripted([1, 2]), FakeLLM()).optimize(solo(), ["t"], steps=1)

    assert result.steps[0].p_value is None
    assert result.steps[0].accepted


def test_scores_are_averaged_over_the_measurements(tmp_path: Path) -> None:
    values = iter([0.0, 1.0, 0.5, 0.0])

    def score(task: str, output: str) -> Score:
        return Score(next(values))

    optimizer = Optimizer(per_example(score), FakeLLM(), repeats=2, alpha=0.2)
    optimizer.optimize(solo(), ["t1", "t2"], steps=0, checkpoint=tmp_path / "run.json")

    start = State.load(tmp_path / "run.json").pool[0]
    assert start.samples == (0.5, 0.25)
    assert start.evaluation.kpi == 0.375
    assert start.evaluation.scores == (0.25, 0.5)


def test_repeats_must_be_able_to_reach_alpha() -> None:
    with pytest.raises(ValueError, match=r"2 repeats can never reach alpha=0\.05"):
        Optimizer(scripted([]), FakeLLM(), repeats=2)
