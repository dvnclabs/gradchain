"""What a run remembers, and how it is saved."""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from gradchain.agent import Agent, Trace
from gradchain.objective import Evaluation

_FORMAT = 1


@dataclass(frozen=True)
class Gradient:
    """The critic's feedback for one agent.

    Attributes:
        agent: Name of the agent.
        instructions: How the agent's instructions should change.
        upstream: How the agent's input should have differed. It becomes the
            downstream feedback of the agent before it.
        blame: Share of the KPI gap attributed to this agent, from 0 to 1.
        expected_delta: KPI change the critic predicts if the change is applied.
    """

    agent: str
    instructions: str
    upstream: str
    blame: float
    expected_delta: float


@dataclass(frozen=True)
class Step:
    """One attempted update and its measured outcome.

    Attributes:
        index: Position in the run, starting at 0.
        parent: Index of the step that produced the chain this step started from, or
            ``None`` when it started from the chain the run began with.
        agents: The candidate chain, kept or not.
        updated: Names of the agents whose instructions changed.
        summaries: One line per updated agent describing the change.
        lr: Step size used.
        expected_delta: The critic's predicted KPI change for the updated agents.
        kpi_before: KPI of the chain the step started from.
        kpi_after: KPI of the candidate. ``None`` when screening dropped the candidate
            before it was measured on every input.
        p_value: Chance of a gain this large if the candidate were no better, from the
            repeated measurements. ``None`` with a single measurement.
        accepted: Whether the candidate was kept.
    """

    index: int
    parent: int | None
    agents: tuple[Agent, ...]
    updated: tuple[str, ...]
    summaries: tuple[str, ...]
    lr: float
    expected_delta: float
    kpi_before: float
    kpi_after: float | None = None
    p_value: float | None = None
    accepted: bool = False
    cost: float = 0.0
    refused: bool = False
    repairs: int = 0

    @property
    def delta(self) -> float | None:
        """Measured KPI change, or ``None`` when screening dropped the candidate."""
        return None if self.kpi_after is None else self.kpi_after - self.kpi_before


@dataclass
class Candidate:
    """A measured chain the search can build on.

    Attributes:
        agents: The chain.
        traces: The traces of one measurement, for the backward pass.
        evaluation: The KPI and per-input scores averaged over every measurement, with
            the feedback of the measurement in ``traces``.
        samples: The KPI of each measurement.
        origin: Index of the step that produced the chain, or ``None`` for the chain
            the run began with.
        gradients: The critic's gradients, computed the first time the chain is picked.
        proposals: Number of steps that have started from this chain.
    """

    agents: tuple[Agent, ...]
    traces: tuple[Trace, ...]
    evaluation: Evaluation
    samples: tuple[float, ...]
    origin: int | None = None
    gradients: tuple[Gradient, ...] = ()
    proposals: int = 0


@dataclass
class State:
    """Everything a run needs to continue where it stopped.

    Attributes:
        pool: Every chain that was kept, starting with the chain the run began with.
        steps: Every finished step.
        pending: A proposed step that has not been measured yet.
        calls: Model calls made so far.
    """

    pool: list[Candidate]
    steps: list[Step] = field(default_factory=list)
    pending: Step | None = None
    calls: int = 0
    cost: float = 0.0

    def save(self, path: Path) -> None:
        """Write the state to ``path``, replacing the file in one move."""
        scratch = path.with_name(path.name + ".tmp")
        scratch.write_text(json.dumps({"version": _FORMAT, **asdict(self)}), encoding="utf-8")
        os.replace(scratch, path)

    @classmethod
    def load(cls, path: Path) -> State:
        """Read a state written by ``save``."""
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict) or data.get("version") != _FORMAT:
            raise ValueError(f"{path} is not a checkpoint this version of gradchain can read")
        return cls(
            pool=[_candidate(item) for item in data["pool"]],
            steps=[_step(item) for item in data["steps"]],
            pending=_step(data["pending"]) if data["pending"] else None,
            calls=data["calls"],
            cost=float(data.get("cost", 0.0)),
        )


def _agents(items: list[dict[str, Any]]) -> tuple[Agent, ...]:
    return tuple(Agent(**item) for item in items)


def _step(item: dict[str, Any]) -> Step:
    fields = {
        "agents": _agents(item["agents"]),
        "updated": tuple(item["updated"]),
        "summaries": tuple(item["summaries"]),
    }
    return Step(**{**item, **fields})


def _candidate(item: dict[str, Any]) -> Candidate:
    evaluation = item["evaluation"]
    fields = {
        "agents": _agents(item["agents"]),
        "traces": tuple(Trace(trace["input"], tuple(trace["outputs"])) for trace in item["traces"]),
        "evaluation": Evaluation(
            evaluation["kpi"],
            evaluation["feedback"],
            tuple(evaluation["scores"]),
            cost=float(evaluation.get("cost", 0.0)),
            refused=bool(evaluation.get("refused", False)),
        ),
        "samples": tuple(item["samples"]),
        "gradients": tuple(Gradient(**gradient) for gradient in item["gradients"]),
    }
    return Candidate(**{**item, **fields})
