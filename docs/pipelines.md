# Optimizing a pipeline you already have

gradchain can run a chain for you, and it can also tune the prompts of a pipeline that already exists. You keep your code, your model client and your tools. gradchain only needs to know which prompts it may change and how to run the pipeline with a given set of them.

```mermaid
flowchart LR
    O[Optimizer] -- "instructions by name" --> P["Your pipeline<br/>(any code, any model)"]
    I[One input] --> P
    P -- "one output per stage" --> O
    O --> K{{Objective}}
    K -- "KPI + feedback" --> C[Critic]
    C -- "rewritten instructions" --> O
```

## The contract

A pipeline is a function that takes the instructions by agent name and one input, and returns what each stage produced, in order:

```python
def my_pipeline(instructions: dict[str, str], task: str) -> list[str]:
    notes = triage_model.generate(system=instructions["triage"], prompt=task)
    queue = router_model.generate(system=instructions["router"], prompt=f"{task}\n\n{notes}")
    return [notes, queue]
```

Declare one `Agent` per prompt you want tuned. The `role` says what the stage is for, which the critic reads and never changes. The `instructions` are the prompt's current text.

```python
from gradchain import Agent, AnthropicLLM, Optimizer, per_example

agents = [
    Agent(
        "triage",
        role="Reads the ticket and notes what the customer needs.",
        instructions=TRIAGE_PROMPT,
    ),
    Agent("router", role="Names the queue the ticket belongs in.", instructions=ROUTER_PROMPT),
]

optimizer = Optimizer(per_example(score), AnthropicLLM(), pipeline=my_pipeline)
result = optimizer.optimize(agents, inputs=tickets)

answer = my_pipeline(result.instructions, "I was charged twice.")[-1]
```

With `pipeline` set, the model you pass to `Optimizer` only acts as the critic. Your pipeline makes its own model calls. `result.instructions` holds the tuned prompts in the form your pipeline takes.

## What the outputs are for

The critic reads every stage's output. For each agent it sees the input, what the previous stage produced, and what this stage produced. That is how it decides which prompt to blame.

| Your pipeline | What to return |
|---|---|
| One prompt | The output as a plain string |
| Several prompts in sequence | One output per agent, in the order of the agents |
| A stage that uses tools or loops | A text summary of what that stage did and produced |
| Branches, where only some stages run | An empty string for a stage that did not run |

The critic treats each stage's output as the next stage's input. That fits a sequence exactly. For a pipeline with another shape, put what the next stage needs to know into the output text.

## Rules

- The pipeline must return one output per agent, or gradchain raises a `ValueError`.
- It is called from several threads at once. Set `max_workers=1` if it is not thread-safe.
- One run of the pipeline on one input counts as one call toward `max_calls`.
- `optimizer.evaluate(agents, inputs)` runs the pipeline too, so hold-out checks work the same way.
