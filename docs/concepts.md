# How gradchain works

gradchain treats a chain of LLM agents like a small neural network whose weights are text. The KPI plays the role of the loss, a critic model computes gradients in words, and the optimizer rewrites each agent's instructions to follow them. This page walks through each piece and the loop that ties them together.

## The pieces

| Piece | What it is | In code |
|---|---|---|
| Agent | One stage of the chain: a fixed role plus editable instructions | `Agent(name, role, instructions)` |
| Chain | Agents that run in order on every input, or [a pipeline of your own](pipelines.md) | `Sequence[Agent]` |
| Trace | One input carried through the chain, with every agent's output | `Trace` |
| Objective | Turns the traces of a forward pass into a number and an explanation | `Callable[[Sequence[Trace]], Evaluation]` |
| Critic | The model that computes gradients and rewrites instructions | `Optimizer(..., critic=...)` |
| Optimizer | Runs the loop and keeps the best chain it finds | `Optimizer.optimize` |

The analogy to gradient descent, term by term:

| Gradient descent | gradchain |
|---|---|
| Weights | Each agent's `instructions` |
| Forward pass | Every input runs through the agents in order |
| Loss | The objective's KPI, plus feedback text that explains it |
| Gradient | The critic's description of how one agent's instructions should change |
| Backpropagation | Each agent's critique of its input becomes feedback for the agent before it |
| Learning rate | An edit budget: the share of the instructions one step may rewrite |
| Line search | A rejected step is dropped, and the next one tries another agent or a smaller step |
| Population | The chains that are each the best on some input, kept as starting points |

## The loop

```mermaid
flowchart TD
    S([Start]) --> M[Measure the starting chain]
    M --> D{Target reached, or<br/>a budget spent?}
    D -- yes --> X([Return the best chain])
    D -- no --> P["Pick a chain to build on"]
    P --> G["Backward pass: one gradient per agent<br/>(once per chain)"]
    G --> W["Rewrite one agent's instructions<br/>within the step size"]
    W --> SC{Better on the<br/>hardest inputs?}
    SC -- "no: drop it" --> D
    SC -- "yes, or screening is off" --> E[Measure on every input]
    E --> Q{KPI improved, and<br/>the gain is not noise?}
    Q -- "yes: keep the chain" --> D
    Q -- "no: drop it" --> D
```

Each pass through the loop is one step. The sections below follow the diagram from top to bottom.

## Forward pass

```mermaid
flowchart LR
    T[Task input] --> A1[Agent 1]
    A1 -- output --> A2[Agent 2]
    A2 -- output --> A3[Agent 3]
    T -. original task .-> A2
    T -. original task .-> A3
    A3 -- final output --> K{{Objective}}
    K --> E["KPI + feedback"]
```

Every input runs through the agents in order. The first agent reads the task. Each later agent reads the task and the previous agent's output, so later stages keep sight of the original request. The objective receives full traces, so it can score intermediate outputs as well as the final one.

Inputs run in parallel threads (`max_workers`). The agents inside one chain run one after another.

## Which chain to build on

The optimizer keeps every chain it has accepted. Before each step it picks one of them as the starting point.

```mermaid
flowchart LR
    subgraph pool ["Chains kept so far"]
        A["Chain A<br/>best on inputs 1, 2, 3"]
        B["Chain B<br/>best on input 4"]
        C["Chain C<br/>beaten everywhere by A"]
    end
    A -- "picked 3 times in 4" --> N[Next step]
    B -- "picked 1 time in 4" --> N
    C -. never picked .-> N
```

- `select="pareto"` (the default) first sets aside every chain that another chain outdoes: one that scores at least as well on every input and better on at least one. Among the chains left, it picks at random, in proportion to the number of inputs on which each has the top score. A chain that solves one hard input stays in play even when its average is lower, and its fix can later be combined with the others. This needs a score for each input (`Evaluation.scores`, which `per_example` fills in). Without them it behaves like `"best"`.
- `select="best"` always builds on the chain with the best KPI. This is plain hill climbing.

The picks are random but repeatable: the same `seed` makes the same picks.

## Backward pass

```mermaid
flowchart RL
    E["KPI + feedback"] --> G3[Critic on agent 3]
    G3 -- input gradient --> G2[Critic on agent 2]
    G2 -- input gradient --> G1[Critic on agent 1]
    E -. skip connection .-> G2
    E -. skip connection .-> G1
```

The first time a chain is picked, the critic visits its agents from last to first. For each agent it sees:

- the goal: the current KPI, the target and the direction
- the objective's feedback text
- the agent's role and current instructions
- every example: the task, what the agent received and what it produced
- the feedback passed back by the next agent (for the last agent, the KPI itself)
- the most recent steps that led to this chain, and their outcomes (`memory`)

It replies with four fields:

| Field | Meaning | Used for |
|---|---|---|
| `instructions_gradient` | How this agent's instructions should change | The step |
| `input_gradient` | How this agent's input should have differed | Feedback for the previous agent |
| `blame` | Share of the gap this agent is responsible for, from 0 to 1 | The order in which agents are updated |
| `expected_delta` | Predicted KPI change if the change is applied | Calibration |

The `input_gradient` is what makes this backpropagation. Agent 3's complaint about its input becomes agent 2's downstream feedback, and so on up the chain. Each hop is one model paraphrasing another, so the signal gets vaguer the further it travels. To counter that, every agent also sees the objective's feedback directly, the way a skip connection carries signal past intermediate layers.

The gradients are stored with the chain. Later steps from the same chain reuse them.

## Step

With `update="blame"` (the default) each step rewrites one agent. The critic's blame sets the order, and the KPI checks it:

| Step from the same chain | Agent | Step size |
|---|---|---|
| 1st | most blamed | `lr` |
| 2nd | next most blamed | `lr` |
| ... | until every agent has had a turn | `lr` |
| then | most blamed again | `lr × lr_decay` |

If the critic blamed the wrong agent, the first step fails and the second one tries the agent it ranked next, at full step size. Only after every agent has had a turn does the step size shrink. On equal blame the later agent goes first, because it sits closer to the KPI.

With `update="all"` every agent is rewritten in the same step, and a rejected step only shrinks the step size.

A model cannot take a step of size 0.3 directly, so gradchain translates the step size into an instruction it can follow:

| Step size | Edit budget given to the critic |
|---|---|
| any, with empty instructions | Write a short, focused first version |
| below 0.9 | Change at most about `lr × 100`% of the text and keep the rest verbatim |
| 0.9 or more | Rewrite as much as the gradient calls for |

A chain is given up on when its step size falls below `min_lr`. With the defaults (`lr=0.3`, `lr_decay=0.5`, `min_lr=0.05`) the sizes are 0.3, 0.15 and 0.075, so a chain of two agents gets at most six steps.

## Measure and decide

The candidate is measured in up to two stages.

**Screening (`screen`, off by default).** The candidate first runs on the few inputs its parent scores worst on. If it does no better there, it is dropped without a full measurement. A dropped step costs `screen` inputs where a full one costs all of them. Screening needs a score for each input.

**Full measurement.** The candidate runs on every input. It is kept when both conditions hold:

1. The KPI beats the parent's KPI by more than `tolerance`.
2. With `repeats` of 2 or more, the gain passes a significance test at level `alpha`. See [Noise](objectives.md#noise).

A kept chain joins the pool with the full step size. A dropped one changes nothing, so the best measured KPI never goes down.

## When the run stops

- The best KPI reaches `target`.
- The run has taken `steps` steps.
- The next model call would exceed `max_calls`.
- No chain worth building on has step size left.

## Choosing between `blame` and `all`

When one agent changes per step, every accepted or rejected step tells you something about that agent. When every agent changes at once, a drop in the KPI cannot be traced to any one of them, and good edits get discarded along with bad ones. Start with `blame`. Switch to `all` when the chain is short and its agents rarely interfere with each other.

## Calibration

Every step records the critic's predicted KPI change and the measured one. `Result.calibration()` returns their correlation:

- **Near 1:** the gradients point the right way, and larger steps are safe.
- **Near 0:** the critic is guessing. Try richer feedback, a stronger critic model or smaller steps.
- **Negative:** the critic is consistently wrong. Check the feedback text and the direction of the goal.

It returns `None` with fewer than two measured steps, or when the predictions or measurements never vary. Steps that screening dropped have no measured change and are left out.

## Cost

For a chain of `d` agents, `n` inputs and `r` repeats:

| Event | Calls |
|---|---|
| Measuring the starting chain | `r × n × d` agent calls |
| The first step from a chain | `d` critic calls for its gradients |
| Every step | one critic call per rewritten agent |
| Screening, when it is on | `screen × d` agent calls per step |
| The full measurement, unless screening dropped the step | `r × n × d` agent calls |

Calls made by the objective, such as an LLM judge, come on top, once per measurement.

`optimize(..., max_calls=N)` caps the total. The count covers every agent call and every critic call. With a [pipeline of your own](pipelines.md), one run of the pipeline on one input counts as one call. The run stops before the call that would exceed the cap and returns the best chain so far. `Result.calls` reports what a run used.

To cap spending in money, measure the cost of a short run, divide by `Result.calls`, and set `max_calls` to your budget divided by that cost per call. `AnthropicLLM` adds up `input_tokens` and `output_tokens` for this purpose.

Every example appears in the critic's prompt, so prompt size grows with `n`. Keep the input set small, from 4 to 20 inputs, while you tune the settings.

## Save and resume

```python
result = optimizer.optimize(agents, inputs, steps=30, checkpoint="run.json")
```

With `checkpoint` set, the run is written to that file after every change: once the starting chain is measured, when a step is proposed, and when it has been measured. If the file exists when `optimize` is called, the run continues from it.

```mermaid
flowchart LR
    P[Step proposed] -- saved --> M[Measuring, possibly for days]
    M -- saved --> N[Next step]
    M -. "process dies" .-> R[Restart]
    R -- "measures the same proposal again" --> M
```

A restarted process loses at most the measurement that was in flight. It measures the same proposed chain again, so an objective that recognizes a chain it has seen before can pick up its own work (objectives that implement checkpoint sidecar hooks bind their own state alongside `checkpoint` automatically). The steps and model calls made before the restart count toward `steps` and `max_calls`.

A checkpoint belongs to one starting chain and one list of inputs. Resume with the same settings, or delete the checkpoint to start over.
