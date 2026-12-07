"""The arithmetic of the search: which chains to build on, and whether a gain is noise."""

from __future__ import annotations

import random
from collections.abc import Sequence
from itertools import combinations


def front(vectors: Sequence[Sequence[float]]) -> list[int]:
    """Indices of the vectors that no other vector dominates. Higher is better.

    One vector dominates another when it is at least as high in every position and
    higher in one. What is left is the Pareto front.
    """
    return [
        index
        for index, vector in enumerate(vectors)
        if not any(_dominates(other, vector) for other in vectors)
    ]


def pick(vectors: Sequence[Sequence[float]], rng: random.Random) -> int:
    """Index of one vector drawn at random, weighted by the positions where it is the best."""
    best = [max(column) for column in zip(*vectors, strict=True)]
    wins = [sum(x == top for x, top in zip(vector, best, strict=True)) for vector in vectors]
    return rng.choices(range(len(vectors)), wins)[0]


def p_value(before: Sequence[float], after: Sequence[float]) -> float:
    """Chance of a gain at least this large if both samples came from the same chain.

    An exact one-sided permutation test on the mean. It pools the measurements, regroups
    them in every possible way, and returns the share of regroupings in which ``after``
    does at least as well as it did. It assumes nothing about how the KPI is distributed.
    """
    observed = sum(after)
    floor = observed - 1e-9 * max(1.0, abs(observed))  # equal sums can differ by rounding
    totals = [sum(group) for group in combinations([*before, *after], len(after))]
    return sum(total >= floor for total in totals) / len(totals)


def _dominates(a: Sequence[float], b: Sequence[float]) -> bool:
    pairs = list(zip(a, b, strict=True))
    return all(x >= y for x, y in pairs) and any(x > y for x, y in pairs)
