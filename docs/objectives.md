# Writing objectives

The objective is the only place where gradchain learns what "better" means. It deserves more care than any setting.

```mermaid
flowchart LR
    T["Traces from one forward pass"] --> O{{Objective}}
    O --> K["kpi: the number to move"]
    O --> F["feedback: why it is that number"]
    K --> A[Keep or drop the step]
    F --> C[Critic, at every agent]
```

## The contract

```python
def objective(traces: Sequence[Trace]) -> Evaluation: ...
```

The objective receives one `Trace` per input, all from the same forward pass, and returns an `Evaluation`:

| Field | Meaning |
|---|---|
| `kpi` | The number to move. It must be finite. |
| `feedback` | Free text that the critic reads at every stage of the backward pass. |
| `scores` | Optional. One score per input, in input order, where better scores move the same way as a better KPI. |

Scores are worth providing whenever the KPI is built from per-input results. They let the optimizer keep chains that win on different inputs (`select="pareto"`) and try a candidate on the hardest inputs before paying for a full measurement (`screen`). [How gradchain works](concepts.md#which-chain-to-build-on) explains both.

## Per-example scores

Most KPIs are an average of per-input scores. `per_example` builds the objective from a scoring function:

```python
from gradchain import Score, per_example


def score(task: str, output: str) -> Score:
    value = ...
    return Score(value, feedback="why")


objective = per_example(score)  # the mean
objective = per_example(score, aggregate=min)  # the worst case
```

The feedback becomes one line per input, such as `example 2: 0.4 (missed the deadline)`, which tells the critic which inputs to look at. The scores are passed on in `Evaluation.scores`.

## Aggregate KPIs

Some numbers only exist for the whole batch: a click-through rate, revenue, a 95th-percentile latency. Write the objective directly and use the feedback to describe what drove the number.

```python
from gradchain import Evaluation


def objective(traces):
    report = run_campaign([trace.output for trace in traces])
    return Evaluation(report.click_through_rate, feedback=report.breakdown())
```

## Feedback

Compare two ways of explaining the same score:

| Feedback | What the critic can do with it |
|---|---|
| `score 0.42` | Guess |
| `Flesch 38 (target 70): too dense, sentences average 31 words. Missing keyword: booster.` | Shorten sentences and add the keyword |

Good feedback names the failure, points to where it happened, and says which direction is better. When the KPI comes from code, that code usually already knows why a case failed. Put it in the feedback.

## LLM judges

When no metric exists, a model can score outputs, for example a panel of simulated customers rating an ad. Judges make the loop possible for subjective goals, with three caveats:

1. **The optimizer learns to please the judge.** Keep the judge's prompt fixed, and hold some judges back (personas the optimizer never sees, for instance) to check that gains carry over.
2. **Judges are noisy.** Measure the noise, then set `tolerance` above it or use `repeats`. See [Noise](#noise).
3. **Shared blind spots.** A judge from the same model family as the critic may miss the same things. A different model, or a panel of several, reduces the risk.

The [marketing notebook](../examples/03_marketing_campaign.ipynb) builds a persona panel with a hold-out group.

## Noise

A noisy KPI can rise by luck. If the optimizer keeps a chain because of one lucky measurement, every later step is compared with a number the chain cannot reproduce, and the run stalls. Two settings guard against that.

**`tolerance`** is the smallest gain that counts. Estimate the noise before you optimize by measuring the same chain several times:

```python
import statistics

measurements = [optimizer.evaluate(agents, inputs, repeat_index=i).kpi for i in range(5)]
print(statistics.stdev(measurements))
```

Passing `repeat_index=i` advances the deterministic seed slot for seeded cached objectives so each call draws an independent sample instead of hitting slot 0's cache; non-seeded objectives ignore it. A tolerance of about twice that standard deviation turns away most lucky steps.

**`repeats`** measures every chain several times. The KPI becomes the mean, and a step must also pass a significance test: an exact permutation test on the two sets of measurements.

```mermaid
flowchart LR
    B["Parent: 2.0%, 2.1%, 2.2%"] --> T{"Pool all six.<br/>How many of the 20 ways to split them<br/>favor the candidate this much?"}
    C["Candidate: 2.4%, 2.5%, 2.6%"] --> T
    T -- "1 in 20: p = 0.05" --> A[Keep the step]
    T -- "more: p > alpha" --> R[Drop the step]
```

The test asks one question: if the candidate were no better than its parent, how often would chance alone split the pooled measurements this much in its favor? That share is the p-value, and the step is kept when it is at most `alpha` (0.05 by default). The test assumes nothing about how the KPI is distributed, so it works for rates, revenue and scores alike.

| `repeats` | Smallest possible p-value | What it takes to keep a step at `alpha=0.05` |
|---|---|---|
| 1 | no test | A gain above `tolerance` |
| 2 | 0.17 | Cannot pass. gradchain rejects this setting. |
| 3 | 0.05 | Every candidate measurement beats every parent measurement |
| 4 | 0.014 | A clear separation, with room for one overlap |
| 5 | 0.004 | A clear difference in means |

Every measurement is a full forward pass, so `repeats=3` triples the cost of each step. Each `Step` records its `p_value`, which shows how close the rejected steps came.

### What each setting buys

The table shows how often a step is kept under each setting. It comes from a simulation in which one measurement of a chain is its true KPI plus Gaussian noise, and "sd" is the standard deviation of that noise. Each cell covers 20,000 simulated steps. The "No gain" column is the lucky steps: candidates that changed nothing. The other columns are candidates whose true KPI is higher by 1 to 4 sd.

| Setting | Measurements per chain | No gain | 1 sd | 2 sd | 3 sd | 4 sd |
|---|---|---|---|---|---|---|
| `repeats=1`, `tolerance=0` | 1 | 50% | 76% | 92% | 98% | >99% |
| `repeats=1`, `tolerance` of 2 sd | 1 | 8% | 25% | 49% | 76% | 92% |
| `repeats=3` | 3 | 5% | 26% | 62% | 89% | 98% |
| `repeats=4` | 4 | 4% | 32% | 76% | 97% | >99% |
| `repeats=5` | 5 | 5% | 41% | 88% | >99% | >99% |

`uv run python -m benchmarks.noise` reproduces the table. Three things follow:

- **The defaults suit an exact KPI.** With one measurement and no tolerance, half of the steps that change nothing are kept.
- **Repeats beat a tolerance.** Three measurements keep fewer lucky steps than a tolerance of 2 sd (5% against 8%) and more of the gains that are there (62% against 49% at 2 sd), for three times the measurements.
- **Small gains are lost under every careful setting.** A gain of 1 sd is kept less than half the time even with five measurements. This is why a noisy KPI calls for few, large steps: raise `lr` so that a step changes enough to stand out.

For KPIs measured on live traffic, the noise follows from the sample size. The [live traffic notebook](../examples/04_live_traffic.ipynb) works through a full example, and the [marketing notebook](../examples/03_marketing_campaign.ipynb) computes how much traffic a step needs to detect a given lift.

## Holding out inputs

Gains on the inputs used for optimization may not carry over to new ones. Split your inputs, optimize on one part, and measure the result on the other:

```python
result = optimizer.optimize(agents, train)
before = optimizer.evaluate(agents, holdout).kpi
after = optimizer.evaluate(result.agents, holdout).kpi
```

A large gap between the training KPI and the hold-out KPI means the instructions were tuned to the specific inputs. More varied training inputs help.
