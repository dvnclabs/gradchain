"""Run every example notebook offline, with a scripted model in place of Claude."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

import gradchain
from gradchain import prompts

EXAMPLES = sorted((Path(__file__).parents[1] / "examples").glob("*.ipynb"))


class ScriptedLLM:
    """Stands in for ``AnthropicLLM`` with fixed replies for agents, judges and the critic."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        pass

    def __call__(self, system: str, prompt: str, /) -> str:
        if system == prompts.BACKWARD_SYSTEM:
            return json.dumps(
                {
                    "instructions_gradient": "Be clearer.",
                    "input_gradient": "Be shorter.",
                    "blame": 0.5,
                    "expected_delta": 0.1,
                }
            )
        if system == prompts.STEP_SYSTEM:
            return json.dumps({"instructions": "Be clear and short.", "summary": "clarified"})
        return "0.4\nA short reply. It has two sentences."


def cells(path: Path, kind: str) -> list[dict[str, Any]]:
    notebook = json.loads(path.read_text(encoding="utf-8"))
    return [cell for cell in notebook["cells"] if cell["cell_type"] == kind]


def source(cell: dict[str, Any]) -> str:
    return "".join(cell["source"])


def test_examples_are_present() -> None:
    assert len(EXAMPLES) >= 4


@pytest.mark.parametrize("path", EXAMPLES, ids=lambda path: path.stem)
def test_notebook_runs_offline(path: Path, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(gradchain, "AnthropicLLM", ScriptedLLM)
    monkeypatch.chdir(tmp_path)  # notebooks may write files, such as a checkpoint
    namespace: dict[str, Any] = {"__name__": "__main__"}
    for cell in cells(path, "code"):
        exec(compile(source(cell), str(path), "exec"), namespace)

    assert isinstance(namespace["result"], gradchain.Result)


@pytest.mark.parametrize("path", EXAMPLES, ids=lambda path: path.stem)
def test_notebook_is_stored_without_outputs(path: Path) -> None:
    for cell in cells(path, "code"):
        assert cell["outputs"] == []
        assert cell["execution_count"] is None


@pytest.mark.parametrize("path", EXAMPLES, ids=lambda path: path.stem)
def test_notebook_includes_a_diagram(path: Path) -> None:
    assert any("```mermaid" in source(cell) for cell in cells(path, "markdown"))
