# gradchain

[![CI](https://github.com/dvnclabs/gradchain/actions/workflows/ci.yml/badge.svg)](https://github.com/dvnclabs/gradchain/actions/workflows/ci.yml)

Gradient descent toward a numeric KPI, run through a chain of LLM agents.

You give gradchain a chain of agents, a set of inputs, and an objective that turns the chain's outputs into one number. It then improves the agents' instructions one step at a time: run the chain, measure the KPI, ask a critic model how each agent should change, rewrite the instructions within a step size, and keep the rewrite only if the KPI improves.

```mermaid
flowchart LR
    I[Inputs] --> C["Chain of agents<br/>(instructions are the weights)"]
    C --> K{{"KPI + feedback"}}
    K --> G["Critic: one gradient per agent,<br/>from last to first"]
    G --> S["Rewrite one agent<br/>within the step size"]
    S --> V{"KPI improved,<br/>beyond the noise?"}
    V -- "yes: keep the chain" --> C
    V -- "no: try the next agent,<br/>then a smaller step" --> S
```

What it is built for:

- **Your own pipeline.** It can run a chain for you, or tune the prompts of a pipeline you already have, whatever code and model that pipeline uses.
- **KPIs that are noisy and cost money.** Repeated measurements with a significance test, a cap on model calls, and runs that resume after a restart.
- **Staying small.** Nine modules and no required dependencies. Any model you can wrap in a function works, and an adapter for Claude is included.

## Documentation

- [How gradchain works](https://github.com/dvnclabs/gradchain/blob/main/docs/concepts.md): the loop, the forward and backward passes, which chain a step builds on, cost, and saving a run, with diagrams.
- [Writing objectives](https://github.com/dvnclabs/gradchain/blob/main/docs/objectives.md): per-example and aggregate KPIs, feedback, LLM judges, noise and hold-out sets.
- [Optimizing a pipeline you already have](https://github.com/dvnclabs/gradchain/blob/main/docs/pipelines.md): the contract between your code and the optimizer.
- [Applications](https://github.com/dvnclabs/gradchain/blob/main/docs/applications.md): what makes a good fit, a table of use cases, a marketing chain in depth, and related work.
- [Benchmark](https://github.com/dvnclabs/gradchain/blob/main/docs/benchmark.md): gradchain next to GEPA and TextGrad on the same tasks.
- [Example notebooks](https://github.com/dvnclabs/gradchain/tree/main/examples): a readability testbed, ticket routing against labeled data, a marketing chain scored by a simulated audience, and a campaign measured on noisy live traffic.

## How it maps to gradient descent

| Gradient descent | gradchain |
|---|---|
| Parameters | Each agent's `instructions` |
| Forward pass | Every input runs through the agents in order |
| Loss | The objective's KPI, plus feedback text that explains it |
| Gradient | The critic's description of how one agent's instructions should change |
| Backpropagation | Each agent's critique of the input it received becomes the feedback for the agent before it |
| Learning rate | An edit budget: the share of the instructions one step may rewrite |
| Line search | A rejected step is dropped, and the next one tries another agent or a smaller step |
| Population | The chains that are each the best on some input, kept as starting points |

## Install

Requires Python 3.10 or later.

```bash
pip install "gradchain[anthropic]"
```

Leave out `[anthropic]` if you bring your own model.

## Usage

```python
from gradchain import Agent, AnthropicLLM, Optimizer, Score, per_example


def score(task: str, output: str) -> Score:
    value = ...  # measure the output, higher is better
    return Score(value, feedback="why it scored this way")


agents = [
    Agent("planner", role="Plan how to handle the task."),
    Agent("writer", role="Produce the final result from the task and the plan."),
]

optimizer = Optimizer(per_example(score), AnthropicLLM(), target=0.9)
result = optimizer.optimize(agents, inputs=["first task", "second task"], steps=20)

print(result.kpi, result.reached_target)
for agent in result.agents:
    print(agent.name, agent.instructions, sep="\n")
```

To run the optimized chain on a new input, call `gradchain.forward(result.agents, task, llm).output`.

`AnthropicLLM` reads credentials from the environment (`ANTHROPIC_API_KEY`, or a profile from `ant auth login`) and defaults to `claude-opus-5-5`. On models that support it, declined requests are retried on Anthropic's recommended fallback model. Pass `fallbacks=False` when you supply a client for Amazon Bedrock, Vertex AI or Microsoft Foundry.

### Bring your own model

An LLM is any callable that takes a system prompt and a user prompt and returns text:

```python
def my_llm(system: str, prompt: str, /) -> str:
    return my_client.generate(system=system, prompt=prompt)
```

The optimizer calls it from several threads at once. Set `max_workers=1` if your client is not thread-safe.

The agents and the critic can use different models. A fast, cheap model for the agents and a stronger one for the critic is a good starting point:

```python
Optimizer(objective, AnthropicLLM("claude-haiku-5-5"), critic=AnthropicLLM("claude-opus-5-5"))
```

### Bring your own pipeline

If the prompts live in a pipeline you already have, pass it as a function. It takes the instructions by agent name and one input, and returns each stage's output in order:

```python
def my_pipeline(instructions: dict[str, str], task: str) -> list[str]:
    plan = my_planner(prompt=instructions["planner"], task=task)
    answer = my_writer(prompt=instructions["writer"], task=task, plan=plan)
    return [plan, answer]


optimizer = Optimizer(per_example(score), AnthropicLLM(), pipeline=my_pipeline)
result = optimizer.optimize(agents, inputs)
my_pipeline(result.instructions, "a new task")
```

The model passed to `Optimizer` then only acts as the critic. See [Optimizing a pipeline you already have](https://github.com/dvnclabs/gradchain/blob/main/docs/pipelines.md).

### A KPI that is noisy and costs money

```python
optimizer = Optimizer(live_objective, llm, critic=critic, repeats=3, lr=0.6)
result = optimizer.optimize(agents, briefs, steps=10, max_calls=500, checkpoint="run.json")
```

`repeats=3` measures every chain three times and keeps a step only when its gain passes a significance test. `max_calls` stops the run before it makes more model calls than you allow. `checkpoint` saves the run after every change, and the same call continues it after a restart. The [live traffic notebook](https://github.com/dvnclabs/gradchain/blob/main/examples/04_live_traffic.ipynb) walks through all three.

## The loop

1. **Pick.** Choose one of the chains kept so far to build on. With per-input scores, it can be any chain that has the top score on some input, unless another chain does at least as well on every input and better on one. Otherwise it is the chain with the best KPI.
2. **Backward.** The first time a chain is picked, the critic visits its agents from last to first. It sees the goal, the KPI feedback, the agent's inputs and outputs, and the feedback passed back by the agent after it. It returns how the agent's instructions should change, how its input should have differed, how much of the gap it is responsible for, and the KPI change it expects.
3. **Step.** One agent's instructions are rewritten within the current step size: the most blamed agent first, then the next one if that step is rejected, then every agent again at a smaller step size. With `update="all"` every agent is rewritten at once.
4. **Measure.** The candidate runs on all inputs, `repeats` times. With `screen` set, it first has to do better on the few inputs its parent scores worst on.
5. **Keep or drop.** The candidate is kept if the KPI improves by more than `tolerance` and, with repeated measurements, the gain passes a significance test. Otherwise it is dropped and nothing changes.

The run stops when the KPI reaches `target`, after `steps` steps, before the call that would exceed `max_calls`, or when no chain has step size left.

## Settings

| Parameter | Default | Meaning |
|---|---|---|
| `critic` | `llm` | Model that computes gradients and rewrites instructions |
| `pipeline` | `None` | A pipeline of your own to tune in place of the built-in chain |
| `target` | `None` | Stop once the KPI reaches this value |
| `maximize` | `True` | Direction of improvement |
| `lr` | `0.3` | Initial step size: the share of the instructions one step may rewrite |
| `lr_decay` | `0.5` | Step size multiplier once every agent has had a turn |
| `min_lr` | `0.05` | A chain is given up on when its step size falls below this value |
| `update` | `"blame"` | `"blame"` rewrites one agent per step, most blamed first. `"all"` rewrites every agent |
| `select` | `"pareto"` | `"pareto"` builds on any chain that has the top score on some input and that no other chain outdoes on all of them. `"best"` builds on the best KPI |
| `screen` | `0` | Number of hard inputs a candidate is tried on before a full measurement |
| `tolerance` | `0.0` | Minimum KPI improvement for a step to count |
| `repeats` | `1` | Measurements per chain. With 2 or more, steps must pass a significance test |
| `alpha` | `0.05` | Significance level of that test |
| `memory` | `5` | Number of past steps shown to the critic |
| `seed` | `0` | Seed for the random picks of `select="pareto"` |
| `max_workers` | `8` | Threads for parallel model calls |
| `on_step` | `None` | Called after every step, for logging |

`optimize()` takes the budgets of a single run:

| Argument | Default | Meaning |
|---|---|---|
| `steps` | `20` | Most steps the run may take |
| `max_calls` | `None` | Most model calls the run may make |
| `checkpoint` | `None` | File the run is saved to, and resumed from if it exists |

## Writing an objective

An objective receives the traces of one forward pass and returns `Evaluation(kpi, feedback)`. Each `Trace` holds the input and every agent's output, so the KPI can depend on intermediate stages as well as the final one.

`per_example(score)` covers the common case: `score(task, output)` returns a float or a `Score(value, feedback)` for each input, and the KPI is their mean (pass `aggregate=` to change that). When the KPI only exists in aggregate, write the objective directly:

```python
from gradchain import Evaluation


def objective(traces):
    kpi = measure([trace.output for trace in traces])
    return Evaluation(kpi, feedback="what drove the number")
```

Feedback matters more than any setting. The critic reads it at every stage, so a breakdown of which inputs scored low and why produces much sharper gradients than the number alone. [Writing objectives](https://github.com/dvnclabs/gradchain/blob/main/docs/objectives.md) covers feedback, LLM judges and noisy KPIs in more depth.

## Cost

With `d` agents and `n` inputs, each step makes `n × d` agent calls and one critic call per rewritten agent, plus `d` critic calls the first time a chain is built on. `max_calls` caps the total and `Result.calls` reports it. Keep the input set small while you tune the settings. See [Cost](https://github.com/dvnclabs/gradchain/blob/main/docs/concepts.md#cost) for the full breakdown.

## Reading the result

`Result` holds the best chain, its KPI, the starting KPI, the model calls made, and every attempted `Step`, rejected ones included. `Result.instructions` gives the best chain's instructions by agent name. `Result.calibration()` returns the correlation between the critic's predicted KPI changes and the measured ones. A value near 1 means the gradients point the right way. A value near 0 means the critic is guessing, and smaller steps or a stronger critic model are worth trying.

## Limitations

- LLM gradients can be wrong. Keeping only measured improvements stops the KPI from ever going down, but it cannot make a weak critic useful.
- A noisy KPI needs `repeats`, or a `tolerance` above its noise level. Without them the loop keeps lucky steps.
- Gains on the inputs used for optimization may not carry over to new ones. Hold some inputs back and measure the final chain on them with `optimizer.evaluate(result.agents, holdout)`.
- The backward pass assumes a sequence of stages. A pipeline with branches or loops still works, but the critic's view of who received what is an approximation.

## Development

```bash
uv sync
uv run pytest
uv run ruff check
uv run ruff format --check
uv run mypy
```

The benchmark has its own dependencies and tests. See [benchmarks](https://github.com/dvnclabs/gradchain/tree/main/benchmarks).

## License

MIT. See [LICENSE](https://github.com/dvnclabs/gradchain/blob/main/LICENSE).
