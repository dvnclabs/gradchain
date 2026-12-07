from __future__ import annotations

import random
from collections.abc import Sequence
from typing import Any

import pytest

from gradchain import _search


class FixedPick(random.Random):
    """Records the weights it is given and always picks the last option."""

    weights: Sequence[float] | None = None

    def choices(self, population: Any, weights: Any = None, **options: Any) -> list[Any]:
        self.weights = weights
        return [population[-1]]


@pytest.mark.parametrize(
    ("vectors", "expected"),
    [
        ([(1, 0), (0, 1), (0, 0)], [0, 1]),
        ([(1, 1), (1, 0), (1, 1)], [0, 2]),
        ([(0.5,), (1.0,), (0.2,)], [1]),
        ([(0.9, 0.9), (1, 0), (0, 1)], [0, 1, 2]),
    ],
)
def test_front_keeps_the_vectors_nothing_dominates(
    vectors: list[tuple[float, ...]], expected: list[int]
) -> None:
    assert _search.front(vectors) == expected


def test_pick_weights_each_vector_by_the_positions_where_it_is_best() -> None:
    rng = FixedPick()

    assert _search.pick([(1, 0, 0), (1, 1, 0), (0.5, 0.5, 0)], rng) == 2
    assert rng.weights == [2, 3, 1]


@pytest.mark.parametrize(
    ("before", "after", "expected"),
    [
        ([1, 2, 3], [4, 5, 6], 1 / 20),
        ([1, 2, 3], [2, 3, 10], 5 / 20),
        ([4, 5, 6], [1, 2, 3], 1.0),
        ([1, 1], [1, 1], 1.0),
        ([5], [1, 2, 3], 1.0),
    ],
)
def test_p_value_is_the_share_of_regroupings_that_do_as_well(
    before: list[float], after: list[float], expected: float
) -> None:
    assert _search.p_value(before, after) == pytest.approx(expected)


def test_p_value_counts_sums_that_differ_only_by_rounding() -> None:
    assert 0.1 + 0.2 != 0.3

    assert _search.p_value([0.3, 0.0], [0.1, 0.2]) == pytest.approx(4 / 6)
