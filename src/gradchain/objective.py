"""Objectives: how traces become a KPI."""

from __future__ import annotations

import statistics
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import TypeAlias

from gradchain.agent import Trace


@dataclass(frozen=True)
class Evaluation:
    """A KPI measurement.

    Attributes:
        kpi: The number being optimized.
        feedback: Text explaining the number, such as which examples scored low and
            why. The critic sees it at every stage, so detailed feedback produces
            sharper gradients.
        scores: One score per input, in input order, where a better score moves the
            same way as a better KPI. Leave it empty when the KPI only exists for the
            whole batch. With scores the optimizer can keep several strong chains
            (``select="pareto"``) and try candidates on the hardest inputs first
            (``screen``).
        cost: External evaluation cost incurred to produce this measurement (for
            example simulation tokens or dollars). Tracked against ``max_cost``.
        refused: ``True`` when a pre-spend validation gate rejected the candidate
            before running the expensive evaluation. Refused steps trigger zero-cost
            repair rewrites without shrinking the step size.
    """

    kpi: float
    feedback: str = ""
    scores: tuple[float, ...] = ()
    cost: float = 0.0
    refused: bool = False


@dataclass(frozen=True)
class Score:
    """A per-example score with an optional explanation."""

    value: float
    feedback: str = ""
    cost: float = 0.0
    refused: bool = False


Objective: TypeAlias = Callable[[Sequence[Trace]], Evaluation]
"""Maps the traces of one forward pass to an ``Evaluation``."""

Scorer: TypeAlias = Callable[[str, str], float | Score]
"""Scores one example from its task input and the chain's final output."""


def per_example(
    score: Scorer,
    aggregate: Callable[[Sequence[float]], float] = statistics.fmean,
) -> Objective:
    """Build an objective from a function that scores one example at a time.

    The KPI is ``aggregate`` over the example scores (the mean by default), the
    feedback lists every score with its explanation, and the scores themselves are kept
    in ``Evaluation.scores``. Per-example ``cost`` values are summed and ``refused`` is
    propagated when any example was rejected by a pre-spend gate.
    """

    def objective(traces: Sequence[Trace]) -> Evaluation:
        values: list[float] = []
        lines: list[str] = []
        total_cost = 0.0
        any_refused = False
        for index, trace in enumerate(traces):
            result = score(trace.input, trace.output)
            scored = result if isinstance(result, Score) else Score(float(result))
            values.append(scored.value)
            total_cost += scored.cost
            any_refused = any_refused or scored.refused
            line = f"example {index}: {scored.value:.6g}"
            lines.append(f"{line} ({scored.feedback})" if scored.feedback else line)
        return Evaluation(
            aggregate(values),
            "\n".join(lines),
            tuple(values),
            cost=total_cost,
            refused=any_refused,
        )

    return objective
