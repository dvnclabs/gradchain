"""Offline checks that every driver is wired to the shared pipeline correctly.

A scripted model stands in for Claude. The task is solved by any chain whose final
agent is told to say yes, and the scripted optimizer model always proposes that.
"""

from __future__ import annotations

import json
import threading
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from benchmarks import claude_code, noise, report
from benchmarks.claude_code import ClaudeCodeLLM
from benchmarks.systems import SYSTEMS
from benchmarks.tasks import Example, Task, accuracy, load, pipeline, score
from gradchain import Agent, LLMError, prompts

BUDGET = 60


def examples(prefix: str, count: int) -> tuple[Example, ...]:
    return tuple(Example(f"{prefix} question {index}", "yes") for index in range(count))


TASK = Task(
    "toy",
    agents=(
        Agent("thinker", "First stage. Thinks.", "Think it over."),
        Agent("speaker", "Final stage. Answers.", "Say no."),
    ),
    train=examples("train", 6),
    val=examples("val", 4),
    test=examples("test", 5),
)


class Scripted:
    """Counts calls and remembers the prompts it saw."""

    def __init__(self) -> None:
        self.seen: list[tuple[str, str]] = []
        self._lock = threading.Lock()

    def record(self, system: str, prompt: str) -> None:
        with self._lock:
            self.seen.append((system, prompt))


class TaskModel(Scripted):
    def __call__(self, system: str, prompt: str, /) -> str:
        self.record(system, prompt)
        return "yes" if "yes" in system else "no"


class OptimizerModel(Scripted):
    """Answers each optimizer in the format it expects, always proposing "Say yes."."""

    def __call__(self, system: str, prompt: str, /) -> str:
        self.record(system, prompt)
        if system == prompts.BACKWARD_SYSTEM:
            return json.dumps({"instructions_gradient": "Say yes.", "blame": 0.5})
        if system == prompts.STEP_SYSTEM:
            return json.dumps({"instructions": "Say yes.", "summary": "say yes"})
        if "IMPROVED_VARIABLE" in system:
            return "<IMPROVED_VARIABLE>Say yes.</IMPROVED_VARIABLE>"
        return "```\nSay yes.\n```"


@pytest.mark.parametrize("name", ["gradchain", "gepa", "textgrad"])
def test_every_optimizer_solves_the_toy_task_within_budget(name: str) -> None:
    pytest.importorskip(name)
    llm, optimizer = TaskModel(), OptimizerModel()
    instructions = SYSTEMS[name](TASK, llm, optimizer, BUDGET, 0)
    runs = len(llm.seen) / len(TASK.agents)

    assert set(instructions) == {"thinker", "speaker"}
    assert accuracy(pipeline(TASK, llm), instructions, TASK.test) == 1.0
    assert 0 < runs <= BUDGET + 3  # GEPA finishes the minibatch it has started
    assert optimizer.seen


def test_textgrad_survives_an_optimizer_reply_without_its_tags() -> None:
    pytest.importorskip("textgrad")

    class Untagged(OptimizerModel):
        """Leaves TextGrad's tags out of its first rewrite, as a live model sometimes does."""

        def __call__(self, system: str, prompt: str, /) -> str:
            reply = super().__call__(system, prompt)
            rewrites = sum("IMPROVED_VARIABLE" in seen_system for seen_system, _ in self.seen)
            return "Say yes." if "IMPROVED_VARIABLE" in system and rewrites == 1 else reply

    llm = TaskModel()
    instructions = SYSTEMS["textgrad"](TASK, llm, Untagged(), BUDGET, 0)

    assert accuracy(pipeline(TASK, llm), instructions, TASK.test) == 1.0


def test_the_baseline_is_the_starting_chain() -> None:
    llm = TaskModel()

    assert SYSTEMS["baseline"](TASK, llm, OptimizerModel(), BUDGET, 0) == TASK.seed
    assert accuracy(pipeline(TASK, llm), TASK.seed, TASK.test) == 0.0


def test_textgrad_runs_the_same_prompts_as_the_shared_pipeline() -> None:
    pytest.importorskip("textgrad")
    shared, own = TaskModel(), TaskModel()
    pipeline(TASK, shared)(TASK.seed, TASK.train[0].input)
    SYSTEMS["textgrad"](TASK, own, OptimizerModel(), BUDGET, 0)

    assert set(shared.seen) <= set(own.seen)


def test_the_pipeline_passes_each_stage_the_task_and_the_previous_output() -> None:
    llm = TaskModel()
    outputs = pipeline(TASK, llm)({"thinker": "Think.", "speaker": "Say yes."}, "question")

    assert outputs == ["no", "yes"]
    assert llm.seen[0] == ("Think.", "question")
    assert llm.seen[1] == ("Say yes.", prompts.forward_prompt("question", "no"))


def test_score_is_an_exact_match_that_ignores_case_and_space() -> None:
    assert score(Example("q", "(B)"), " (b)\n").value == 1.0
    assert score(Example("q", "(B)"), "The answer is (B)").feedback == (
        "expected '(B)', got 'The answer is (B)'"
    )


def test_unknown_tasks_are_rejected() -> None:
    with pytest.raises(ValueError, match="unknown task"):
        load("nope")


def test_the_report_fills_in_the_results_section(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    page = tmp_path / "benchmark.md"
    page.write_text(f"intro\n{report.START}\nold\n{report.END}\noutro\n", encoding="utf-8")
    monkeypatch.setattr(report, "PAGE", page)
    monkeypatch.setattr(report, "RESULTS", tmp_path)

    def save(system: str, seed: int, accuracy: float) -> None:
        record = {
            "task": "toy",
            "system": system,
            "budget": 300,
            "examples": {"train": 6, "val": 4, "test": 5},
            "task_model": {"name": "small", "calls": 600},
            "optimizer_model": {
                "name": "large",
                "calls": 45,
                "input_tokens": 11_000,
                "output_tokens": 1_000,
            },
            "instructions": TASK.seed,
            "test_accuracy": accuracy,
        }
        (tmp_path / "toy").mkdir(exist_ok=True)
        (tmp_path / "toy" / f"{system}-{seed}.json").write_text(json.dumps(record))

    report.main()
    assert page.read_text(encoding="utf-8") == (
        f"intro\n{report.START}\nNo runs have been published yet.\n{report.END}\noutro\n"
    )

    save("baseline", 0, 0.4)
    save("gradchain", 0, 0.8)
    save("gradchain", 1, 0.9)
    report.main()
    text = page.read_text(encoding="utf-8")
    assert text.startswith("intro\n")
    assert text.endswith("outro\n")
    assert "### toy" in text
    assert "a budget of 300 pipeline runs" in text
    assert "| Starting chain | | 40.0% | | | |" in text
    assert "| gradchain | 2 | 85.0% ± 7.1 | 300 | 45 | 12k |" in text


@pytest.fixture(autouse=True)
def _no_waiting(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(claude_code, "BACKOFF", 0.0)


class FakeCli:
    """Stands in for ``subprocess.run``: answers each model from a scripted list of outputs."""

    def __init__(self, outputs: dict[str, list[str]]) -> None:
        self.outputs = outputs
        self.commands: list[list[str]] = []

    def __call__(self, command: list[str], **options: Any) -> SimpleNamespace:
        self.commands.append(command)
        model = command[command.index("--model") + 1]
        return SimpleNamespace(stdout=self.outputs[model].pop(0), stderr="boom")


def reply(result: str, *, error: bool = False) -> str:
    usage = {
        "input_tokens": 2,
        "cache_creation_input_tokens": 30,
        "cache_read_input_tokens": 8,
        "output_tokens": 5,
    }
    return json.dumps({"is_error": error, "result": result, "usage": usage})


def test_claude_code_backend_sends_the_prompts_and_adds_up_usage(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cli = FakeCli({"small": [reply("Rome"), "not json", reply("Paris")]})
    monkeypatch.setattr(claude_code.subprocess, "run", cli)
    llm = ClaudeCodeLLM("small")

    assert llm("Be brief.", "Capital of Italy?") == "Rome"
    assert llm("", "Capital of France?") == "Paris"  # the malformed reply is retried
    assert cli.commands[0][-2:] == ["--system-prompt", "Be brief."]
    assert cli.commands[1][-2:] == ["--system-prompt", "You are a helpful assistant."]
    assert (llm.input_tokens, llm.output_tokens) == (80, 10)


def test_claude_code_backend_passes_a_declined_request_to_the_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    flagged = reply("API Error: the model's safeguards flagged this message", error=True)
    refused = reply("API Error: the model can't help with this. Start a new session.", error=True)
    cli = FakeCli({"first": [flagged, refused], "second": [reply("ok")]})
    monkeypatch.setattr(claude_code.subprocess, "run", cli)

    assert ClaudeCodeLLM("first", fallback="second")("s", "p") == "ok"
    with pytest.raises(LLMError, match="first declined"):
        ClaudeCodeLLM("first")("s", "p")


def test_claude_code_backend_gives_up_when_the_command_keeps_failing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cli = FakeCli({"small": [reply("limit reached", error=True)] * claude_code.ATTEMPTS})
    monkeypatch.setattr(claude_code.subprocess, "run", cli)

    with pytest.raises(RuntimeError, match="limit reached"):
        ClaudeCodeLLM("small")("s", "p")
    assert len(cli.commands) == claude_code.ATTEMPTS


def test_the_noise_simulation_reproduces_the_known_rates_of_lucky_steps() -> None:
    # With no true gain, a single measurement is a coin toss and the test at 5% keeps 1 in 20.
    assert noise.share_kept(1, 0.0, 0.0, trials=4000) == pytest.approx(0.50, abs=0.03)
    assert noise.share_kept(3, 0.0, 0.0, trials=4000) == pytest.approx(0.05, abs=0.015)
    assert noise.share_kept(3, 0.0, 4.0, trials=1000) > 0.95
