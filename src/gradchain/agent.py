"""Agents, traces and the forward pass."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import TypeAlias

from gradchain import prompts
from gradchain.llm import LLM

Pipeline: TypeAlias = Callable[[Mapping[str, str], str], "str | Sequence[str]"]
"""An existing pipeline: takes the instructions by agent name and one input, and returns
each agent's output in chain order. A pipeline with one agent may return a plain string."""


@dataclass(frozen=True)
class Agent:
    """One stage of the chain.

    Attributes:
        name: Unique name within the chain.
        role: What the stage is for. Fixed during optimization.
        instructions: How the stage does its job. These are the parameters the
            optimizer rewrites to move the KPI.
    """

    name: str
    role: str
    instructions: str = ""

    def __post_init__(self) -> None:
        if not self.name.strip():
            raise ValueError("agent name must not be empty")
        if not self.role.strip():
            raise ValueError(f"agent {self.name!r} needs a role")


@dataclass(frozen=True)
class Trace:
    """One input carried through the chain.

    Attributes:
        input: The task given to the first agent.
        outputs: ``outputs[k]`` is what agent ``k`` produced.
    """

    input: str
    outputs: tuple[str, ...]

    @property
    def output(self) -> str:
        """The final agent's output."""
        return self.outputs[-1]

    def received(self, index: int) -> str:
        """What agent ``index`` read: the task for the first agent, else the previous output."""
        return self.input if index == 0 else self.outputs[index - 1]


def forward(agents: Sequence[Agent], task: str, llm: LLM) -> Trace:
    """Run ``task`` through the agents in order.

    Every agent after the first sees the original task and the previous agent's output.
    """
    check_chain(agents)
    outputs: list[str] = []
    for agent in agents:
        previous = outputs[-1] if outputs else None
        outputs.append(llm(prompts.forward_system(agent), prompts.forward_prompt(task, previous)))
    return Trace(task, tuple(outputs))


def run_pipeline(pipeline: Pipeline, agents: Sequence[Agent], task: str) -> Trace:
    """Run ``task`` through an existing pipeline, handing it the agents' instructions."""
    outputs = pipeline({agent.name: agent.instructions for agent in agents}, task)
    outputs = (outputs,) if isinstance(outputs, str) else tuple(outputs)
    if len(outputs) != len(agents):
        raise ValueError(
            f"the pipeline returned {len(outputs)} outputs for {len(agents)} agents: "
            "it must return one output per agent, in chain order"
        )
    return Trace(task, outputs)


def check_chain(agents: Sequence[Agent]) -> None:
    """Raise ``ValueError`` unless ``agents`` is a non-empty chain with unique names."""
    if not agents:
        raise ValueError("the chain needs at least one agent")
    names = [agent.name for agent in agents]
    if len(set(names)) != len(names):
        raise ValueError(f"agent names must be unique, got {names}")
