"""The call budget, and saving a run so that it survives a restart."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path

import pytest
from fakes import FakeLLM, chain, make, pluses

from gradchain import Evaluation, Optimizer, Step, Trace, per_example
from gradchain._state import Candidate, Gradient, State


def test_max_calls_stops_the_run_and_keeps_the_best_chain() -> None:
    llm = FakeLLM()
    # Two calls to measure the start, then five per step: two gradients, a rewrite, two agents.
    result = make(llm).optimize(chain(), ["t"], max_calls=10)

    assert result.calls == len(llm.calls) == 10
    assert len(result.steps) == 1
    assert result.kpi == 1


def test_max_calls_must_cover_the_first_measurement() -> None:
    with pytest.raises(ValueError, match="max_calls=1 is too small"):
        make(FakeLLM()).optimize(chain(), ["t"], max_calls=1)


def test_a_run_resumes_from_its_checkpoint(tmp_path: Path) -> None:
    path = tmp_path / "run.json"
    first = make(FakeLLM()).optimize(chain(), ["t"], steps=2, checkpoint=path)
    llm = FakeLLM()
    second = make(llm).optimize(chain(), ["t"], steps=4, checkpoint=path)

    assert first.kpi == 2
    assert second.kpi == 4
    assert second.initial_kpi == 0
    assert second.steps[:2] == first.steps
    assert [step.index for step in second.steps] == [0, 1, 2, 3]
    # The resumed run measures two new candidates and nothing it had measured before.
    assert llm.count("forward") == 4
    assert second.calls == first.calls + len(llm.calls)
    assert not path.with_name("run.json.tmp").exists()


def test_a_finished_run_resumes_without_any_calls(tmp_path: Path) -> None:
    path = tmp_path / "run.json"
    first = make(FakeLLM()).optimize(chain(), ["t"], steps=2, checkpoint=path)
    llm = FakeLLM()
    second = make(llm).optimize(chain(), ["t"], steps=2, checkpoint=path)

    assert second == first
    assert llm.calls == []


def test_the_budget_carries_over_to_a_resumed_run(tmp_path: Path) -> None:
    path = tmp_path / "run.json"
    first = make(FakeLLM()).optimize(chain(), ["t"], max_calls=10, checkpoint=path)
    llm = FakeLLM()
    spent = make(llm).optimize(chain(), ["t"], max_calls=10, checkpoint=path)
    raised = make(llm).optimize(chain(), ["t"], steps=2, max_calls=12, checkpoint=path)

    assert spent == first
    # The interrupted step was already proposed, so only its measurement is left to pay for.
    assert [kind for kind, _ in llm.calls] == ["forward", "forward"]
    assert raised.kpi == 2
    assert raised.calls == 12


def test_a_proposed_step_survives_a_crash(tmp_path: Path) -> None:
    path = tmp_path / "run.json"
    measurements = 0

    def flaky(traces: Sequence[Trace]) -> Evaluation:
        nonlocal measurements
        measurements += 1
        if measurements == 2:
            raise RuntimeError("the ad platform is down")
        return per_example(pluses)(traces)

    with pytest.raises(RuntimeError, match="platform"):
        Optimizer(flaky, FakeLLM()).optimize(chain(), ["t"], steps=1, checkpoint=path)
    llm = FakeLLM()
    result = Optimizer(flaky, llm).optimize(chain(), ["t"], steps=1, checkpoint=path)

    # The restart measures the step that was waiting. It does not ask for a new one.
    assert {kind for kind, _ in llm.calls} == {"forward"}
    assert result.steps[0].accepted
    assert result.kpi == 1


def test_a_measured_step_is_saved_before_the_callback_runs(tmp_path: Path) -> None:
    path = tmp_path / "run.json"

    def broken(step: Step) -> None:
        raise RuntimeError("logging failed")

    with pytest.raises(RuntimeError, match="logging"):
        make(FakeLLM(), on_step=broken).optimize(chain(), ["t"], steps=1, checkpoint=path)
    llm = FakeLLM()
    result = make(llm).optimize(chain(), ["t"], steps=1, checkpoint=path)

    assert llm.calls == []
    assert result.kpi == 1


def test_a_checkpoint_belongs_to_one_chain_and_one_set_of_inputs(tmp_path: Path) -> None:
    path = tmp_path / "run.json"
    make(FakeLLM()).optimize(chain(), ["t"], steps=1, checkpoint=path)

    with pytest.raises(ValueError, match="different chain or different inputs"):
        make(FakeLLM()).optimize(chain(), ["other"], checkpoint=path)
    with pytest.raises(ValueError, match="different chain or different inputs"):
        make(FakeLLM()).optimize(chain("+"), ["t"], checkpoint=path)


@pytest.mark.parametrize("content", ["[]", json.dumps({"version": 0})])
def test_an_unknown_file_is_not_loaded_as_a_checkpoint(tmp_path: Path, content: str) -> None:
    path = tmp_path / "run.json"
    path.write_text(content)

    with pytest.raises(ValueError, match="not a checkpoint"):
        make(FakeLLM()).optimize(chain(), ["t"], checkpoint=path)


def test_state_survives_a_round_trip(tmp_path: Path) -> None:
    agents = tuple(chain("+", "++"))
    step = Step(0, None, agents, ("b",), ("edited",), 0.3, 0.5, 1.0, 2.0, 0.05, accepted=True)
    state = State(
        pool=[
            Candidate(
                agents=agents,
                traces=(Trace("t", ("+", "+++")),),
                evaluation=Evaluation(3.0, "example 0: 3", (3.0,)),
                samples=(3.0, 3.0),
                origin=0,
                gradients=(
                    Gradient("a", "add", "", 0.2, 1.0),
                    Gradient("b", "add", "more", 0.8, 1.0),
                ),
                proposals=2,
            )
        ],
        steps=[step],
        pending=Step(1, 0, agents, ("a",), ("edited",), 0.15, 0.5, 2.0),
        calls=7,
    )
    state.save(tmp_path / "state.json")

    assert State.load(tmp_path / "state.json") == state
