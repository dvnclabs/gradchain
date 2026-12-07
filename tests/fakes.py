"""A scripted model for offline tests.

The fake implements a toy world. Each agent's forward output is the previous output
followed by the agent's instructions, so the chain's final output is all instructions
joined together. The KPI used in most tests counts ``+`` characters in it.
"""

from __future__ import annotations

import json
import re
import threading
from collections.abc import Callable, Mapping
from typing import Any

from gradchain import Agent, Optimizer, per_example, prompts


def between(text: str, tag: str) -> str:
    match = re.search(rf"<{tag}>\n(.*?)\n</{tag}>", text, re.DOTALL)
    return match.group(1) if match else ""


def add_plus(instructions: str) -> str:
    return instructions + "+"


def pluses(task: str, output: str) -> float:
    return output.count("+")


def mentions(task: str, output: str) -> float:
    """How often the output contains the task: a score that differs from input to input."""
    return output.count(task)


def chain(first: str = "", second: str = "") -> list[Agent]:
    return [Agent("a", "First stage.", first), Agent("b", "Second stage.", second)]


def solo(instructions: str = "") -> list[Agent]:
    return [Agent("a", "Only stage.", instructions)]


def make(llm: FakeLLM, **options: Any) -> Optimizer:
    return Optimizer(per_example(pluses), llm, **options)


class FakeLLM:
    """Plays the agents and the critic.

    Args:
        blame: Blame the critic assigns to each agent, 0.5 when not listed.
        edit: How a rewrite changes an agent's instructions.
        edits: Overrides ``edit`` for the agents it names.
        backward_reply: Replaces the critic's whole reply to a backward prompt.
    """

    def __init__(
        self,
        *,
        blame: Mapping[str, float] | None = None,
        edit: Callable[[str], str] = add_plus,
        edits: Mapping[str, Callable[[str], str]] | None = None,
        backward_reply: Callable[[str], str] | None = None,
    ) -> None:
        self.blame = dict(blame or {})
        self.edit = edit
        self.edits = dict(edits or {})
        self.backward_reply = backward_reply
        self.calls: list[tuple[str, str]] = []
        self._lock = threading.Lock()

    def __call__(self, system: str, prompt: str, /) -> str:
        if system == prompts.BACKWARD_SYSTEM:
            kind, reply = "backward", self._backward(prompt)
        elif system == prompts.STEP_SYSTEM:
            kind, reply = "step", self._step(prompt)
        else:
            kind, reply = "forward", self._forward(system, prompt)
        with self._lock:
            self.calls.append((kind, prompt))
        return reply

    def prompts(self, kind: str) -> list[str]:
        return [prompt for call_kind, prompt in self.calls if call_kind == kind]

    def count(self, kind: str) -> int:
        return len(self.prompts(kind))

    def _forward(self, system: str, prompt: str) -> str:
        _, _, instructions = system.partition("\n\n")
        return between(prompt, "previous_stage_output") + instructions

    def _backward(self, prompt: str) -> str:
        if self.backward_reply is not None:
            return self.backward_reply(prompt)
        name = _agent_name(prompt)
        return json.dumps(
            {
                "instructions_gradient": "add a plus",
                "input_gradient": f"more from {name}",
                "blame": self.blame.get(name, 0.5),
                "expected_delta": 1,
            }
        )

    def _step(self, prompt: str) -> str:
        current = between(prompt, "instructions")
        current = "" if current == "(empty)" else current
        edit = self.edits.get(_agent_name(prompt), self.edit)
        return json.dumps({"instructions": edit(current), "summary": "edited"})


def _agent_name(prompt: str) -> str:
    match = re.search(r'<agent name="([^"]+)"', prompt)
    assert match is not None
    return match.group(1)
