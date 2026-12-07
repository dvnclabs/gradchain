"""One driver per optimizer.

Every driver tunes the same pipeline on the same examples, with the same model to reason
with and the same budget of pipeline runs. Each optimizer otherwise keeps its own
defaults and runs the way its documentation recommends. GEPA and TextGrad are imported
inside their drivers, so the others run without them installed.
"""

from __future__ import annotations

import random
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from benchmarks.tasks import WORKERS, Example, Task, accuracy, pipeline, score
from gradchain import LLM, Optimizer, Score, per_example, prompts

Driver = Callable[[Task, LLM, LLM, int, int], dict[str, str]]
"""Takes the task, the task model, the optimizer's model, the budget of pipeline runs
and a seed. Returns the instructions it found, by agent name."""


def baseline(task: Task, llm: LLM, optimizer: LLM, budget: int, seed: int) -> dict[str, str]:
    """The starting chain, untouched."""
    return task.seed


def gradchain(task: Task, llm: LLM, optimizer: LLM, budget: int, seed: int) -> dict[str, str]:
    """gradchain with its defaults. It measures every candidate on all the examples."""
    examples = {example.input: example for example in (*task.train, *task.val)}

    def scorer(task_input: str, output: str) -> Score:
        return score(examples[task_input], output)

    tuner = Optimizer(
        per_example(scorer), optimizer, pipeline=pipeline(task, llm), target=1.0, seed=seed
    )
    # One measurement of the starting chain, then one per step.
    steps = budget // len(examples) - 1
    return tuner.optimize(task.agents, list(examples), steps=steps).instructions


def gepa(task: Task, llm: LLM, optimizer: LLM, budget: int, seed: int) -> dict[str, str]:
    """GEPA with its defaults: it reflects on minibatches of ``train`` and selects on ``val``."""
    import gepa as gepa_lib

    run = pipeline(task, llm)
    names = [agent.name for agent in task.agents]

    class Adapter:
        """Runs the shared pipeline for GEPA and turns its traces into feedback records."""

        propose_new_texts = None

        def evaluate(
            self, batch: list[Example], candidate: dict[str, str], capture_traces: bool = False
        ) -> Any:
            with ThreadPoolExecutor(max_workers=WORKERS) as pool:
                stages = list(pool.map(lambda example: run(candidate, example.input), batch))
            pairs = zip(batch, stages, strict=True)
            scores = [score(example, outputs[-1]) for example, outputs in pairs]
            return gepa_lib.EvaluationBatch(
                outputs=[outputs[-1] for outputs in stages],
                scores=[result.value for result in scores],
                trajectories=list(zip(batch, stages, scores, strict=True)),
            )

        def make_reflective_dataset(
            self, candidate: dict[str, str], eval_batch: Any, components_to_update: list[str]
        ) -> Mapping[str, Sequence[Mapping[str, Any]]]:
            dataset: dict[str, list[dict[str, Any]]] = {}
            for name in components_to_update:
                index = names.index(name)
                dataset[name] = [
                    {
                        "Inputs": {"task": example.input}
                        | ({"previous_stage_output": outputs[index - 1]} if index else {}),
                        "Generated Outputs": outputs[index],
                        "Feedback": f"The pipeline's final answer: {result.feedback}",
                    }
                    for example, outputs, result in eval_batch.trajectories
                ]
            return dataset

    result = gepa_lib.optimize(
        seed_candidate=task.seed,
        trainset=list(task.train),
        valset=list(task.val),
        adapter=Adapter(),
        reflection_lm=lambda prompt: optimizer("", prompt),
        max_metric_calls=budget,
        seed=seed,
    )
    return dict(result.best_candidate)


def textgrad(task: Task, llm: LLM, optimizer: LLM, budget: int, seed: int) -> dict[str, str]:
    """TextGrad, following its authors' prompt-optimization script.

    Each iteration backpropagates a minibatch of three ``train`` examples through the
    chain, takes one optimizer step, and reverts it if accuracy on ``val`` drops.
    """
    import textgrad as tg
    from textgrad.autograd import FormattedLLMCall, StringBasedFunction
    from textgrad.engine import EngineLM

    class Engine(EngineLM):  # type: ignore[misc]
        """Routes TextGrad's model calls to one of the benchmark's models."""

        def __init__(self, model: LLM) -> None:
            self.model = model
            self.model_string = "benchmark"

        def generate(self, prompt: str, system_prompt: str | None = None, **kwargs: Any) -> str:
            return self.model(system_prompt or self.system_prompt, prompt)

        def __call__(self, prompt: str, **kwargs: Any) -> str:
            return self.generate(prompt, **kwargs)

    def check(prediction: Any, target: Any) -> str:
        return score(Example("", target.value), prediction.value).feedback

    forward, backward = Engine(llm), Engine(optimizer)
    tg.set_backward_engine(backward, override=True)
    variables = {
        agent.name: tg.Variable(
            agent.instructions,
            requires_grad=True,
            role_description=f"system prompt of the {agent.name} stage of a pipeline. {agent.role}",
        )
        for agent in task.agents
    }
    first, *later = (variables[agent.name] for agent in task.agents)
    head = tg.BlackboxLLM(forward, first)
    # The same user prompt the shared pipeline builds for every stage after the first.
    template = prompts.forward_prompt("{task}", "{previous}")
    tail = [
        FormattedLLMCall(forward, template, {"task": None, "previous": None}, variable)
        for variable in later
    ]
    loss = StringBasedFunction(check, "Compares the pipeline's final answer with the correct one.")
    descent = tg.TGD(parameters=list(variables.values()), engine=backward)
    run = pipeline(task, llm)

    def values() -> dict[str, str]:
        return {name: variable.value for name, variable in variables.items()}

    batch_size = 3
    rng = random.Random(seed)
    best = accuracy(run, values(), task.val)
    for _ in range((budget - len(task.val)) // (batch_size + len(task.val))):
        previous = values()
        descent.zero_grad()
        losses = []
        for example in rng.sample(task.train, batch_size):
            x = tg.Variable(example.input, requires_grad=False, role_description="task")
            y = tg.Variable(example.target, requires_grad=False, role_description="correct answer")
            output = head(x)
            for stage in tail:
                output = stage(inputs={"task": x, "previous": output})
            losses.append(loss(inputs={"prediction": output, "target": y}))
        tg.sum(losses).backward()
        try:
            descent.step()
            current = accuracy(run, values(), task.val)
        except IndexError:
            # TextGrad raises this when the optimizer model leaves out its reply tags.
            # The step counts as one that did not help.
            current = -1.0
        if current < best:
            for name, variable in variables.items():
                variable.set_value(previous[name])
        else:
            best = current
    return values()


SYSTEMS: dict[str, Driver] = {
    "baseline": baseline,
    "gradchain": gradchain,
    "gepa": gepa,
    "textgrad": textgrad,
}
