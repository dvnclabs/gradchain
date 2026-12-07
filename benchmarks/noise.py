"""How often each acceptance setting keeps a step when the KPI is noisy.

    uv run python -m benchmarks.noise

One measurement of a chain is its true KPI plus Gaussian noise with a standard deviation
of 1. A candidate's true KPI lies ``gain`` above its parent's. A step is kept by
gradchain's own rule: the measured gain must exceed ``tolerance`` and, with two or more
repeats, pass the permutation test at the 5% level. The output is the table in
docs/objectives.md.
"""

from __future__ import annotations

import random
import statistics

from gradchain import _search

TRIALS = 20_000
ALPHA = 0.05
GAINS = (0.0, 1.0, 2.0, 3.0, 4.0)
SETTINGS = ((1, 0.0), (1, 2.0), (3, 0.0), (4, 0.0), (5, 0.0))  # (repeats, tolerance)


def kept(rng: random.Random, repeats: int, tolerance: float, gain: float) -> bool:
    """Whether one simulated step is kept."""
    parent = [rng.gauss(0.0, 1.0) for _ in range(repeats)]
    candidate = [rng.gauss(gain, 1.0) for _ in range(repeats)]
    if statistics.fmean(candidate) - statistics.fmean(parent) <= tolerance:
        return False
    return repeats < 2 or _search.p_value(parent, candidate) <= ALPHA


def share_kept(repeats: int, tolerance: float, gain: float, trials: int = TRIALS) -> float:
    """The share of simulated steps that are kept."""
    rng = random.Random(f"{repeats}:{tolerance}:{gain}")
    return sum(kept(rng, repeats, tolerance, gain) for _ in range(trials)) / trials


def main() -> None:
    print("| repeats | tolerance | " + " | ".join(f"gain of {gain:g} sd" for gain in GAINS) + " |")
    print("|---|---|" + "---|" * len(GAINS))
    for repeats, tolerance in SETTINGS:
        cells = " | ".join(f"{share_kept(repeats, tolerance, gain):.1%}" for gain in GAINS)
        print(f"| {repeats} | {tolerance:g} sd | {cells} |")


if __name__ == "__main__":
    main()
