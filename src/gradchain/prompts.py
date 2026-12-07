"""Prompt templates for the forward, backward and step calls."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from gradchain._state import Step
    from gradchain.agent import Agent, Trace
    from gradchain.objective import Evaluation

BACKWARD_SYSTEM = (
    "You are the critic in an optimization loop. A chain of language-model agents "
    "processes each task in sequence, and a numeric KPI scores the results. For one "
    "agent at a time you work out how its instructions should change to move the KPI "
    "toward the goal, and what it should have received from the agent before it. This "
    "is the textual equivalent of a gradient, so make it specific, actionable and "
    "grounded in the examples you are shown. An agent's role is fixed; only its "
    "instructions can change. Reply with a single JSON object and nothing else."
)

STEP_SYSTEM = (
    "You are the optimizer in an optimization loop. You rewrite one agent's "
    "instructions so they follow a gradient: a critique describing how the "
    "instructions should change to move a KPI toward the goal. Stay within the step "
    "size, keep what already works, and use the outcomes of earlier attempts. An "
    "agent's role is fixed; only its instructions can change. Reply with a single JSON "
    "object and nothing else."
)

_BACKWARD_FIELDS = """\
Reply with a JSON object with these fields:
- "instructions_gradient" (string): how this agent's instructions should change to \
move the KPI toward the goal. Name concrete edits.
- "input_gradient" (string): {input_gradient}
- "blame" (number from 0 to 1): how much of the remaining gap this agent is \
responsible for.
- "expected_delta" (number): the signed KPI change you predict if the instructions \
change is applied, in KPI units."""

_STEP_FIELDS = """\
Reply with a JSON object with these fields:
- "instructions" (string): the complete new instructions.
- "summary" (string): one line describing what you changed."""


def forward_system(agent: Agent) -> str:
    """System prompt for an agent's forward call: its role, then its instructions."""
    if not agent.instructions:
        return agent.role
    return f"{agent.role}\n\n{agent.instructions}"


def forward_prompt(task: str, previous: str | None) -> str:
    """User prompt for a forward call. Later agents see the task and the previous output."""
    if previous is None:
        return task
    return f"{_tag('task', task)}\n\n{_tag('previous_stage_output', previous)}"


def describe_goal(kpi: float, target: float | None, maximize: bool) -> str:
    """One line stating the current KPI, the direction and the distance to the target."""
    direction = "higher is better" if maximize else "lower is better"
    if target is None:
        return f"Current KPI: {kpi:.6g} ({direction}, no fixed target)."
    return (
        f"Current KPI: {kpi:.6g}. Target: {target:.6g} ({direction}). "
        f"Gap to target: {target - kpi:+.6g}."
    )


def backward_prompt(
    agents: Sequence[Agent],
    index: int,
    traces: Sequence[Trace],
    evaluation: Evaluation,
    goal: str,
    downstream: str | None,
    history: Sequence[Step],
    *,
    max_examples: int | None = None,
    maximize: bool = True,
) -> str:
    """User prompt asking the critic for agent ``index``'s gradient."""
    if index == len(agents) - 1:
        downstream_text = "This is the final agent: the KPI scores its output directly."
    else:
        downstream_text = downstream or "The next agent left no feedback on this output."
    if index == 0:
        input_gradient = "leave empty. This agent reads the raw task, which is fixed."
    else:
        input_gradient = (
            "how the output this agent received from the previous agent should have "
            "differed to help it."
        )
    return "\n\n".join(
        [
            _tag("goal", goal),
            _tag("kpi_feedback", evaluation.feedback or "No feedback beyond the KPI value."),
            _agent_block(agents[index], position=f"{index + 1} of {len(agents)}"),
            _tag("downstream_feedback", downstream_text),
            _examples(
                traces, index, evaluation.scores, max_examples=max_examples, maximize=maximize
            ),
            _history(history),
            _BACKWARD_FIELDS.format(input_gradient=input_gradient),
        ]
    )


def step_prompt(agent: Agent, gradient: str, lr: float, history: Sequence[Step]) -> str:
    """User prompt asking the optimizer to rewrite ``agent``'s instructions."""
    return "\n\n".join(
        [
            _agent_block(agent),
            _tag("gradient", gradient),
            _tag("step_size", f"{lr:.2f}. {step_budget(agent.instructions, lr)}"),
            _history(history),
            _STEP_FIELDS,
        ]
    )


def step_budget(instructions: str, lr: float) -> str:
    """Translate the learning rate into an edit budget the model can follow."""
    if not instructions:
        return "The instructions are empty: write a short, focused first version."
    if lr >= 0.9:
        return "Rewrite as much as the gradient calls for."
    return f"Change at most about {round(lr * 100)}% of the text and keep the rest verbatim."


def format_step(step: Step) -> str:
    """One history line: what changed, the step size, predicted and measured effect."""
    changes = "; ".join(
        f"{name}: {summary}" for name, summary in zip(step.updated, step.summaries, strict=True)
    )
    if step.refused:
        measured = "refused by pre-spend gate (0 evaluation cost)"
    elif step.delta is None:
        measured = "no gain on the hardest inputs"
    else:
        measured = f"predicted {step.expected_delta:+.4g}, measured {step.delta:+.4g}"
        if step.p_value is not None:
            measured += f" (p={step.p_value:.2g})"
    if step.cost > 0:
        measured += f", cost {step.cost:g}"
    if step.repairs > 0:
        measured += f", repairs {step.repairs}"
    outcome = "accepted" if step.accepted else "rejected and reverted"
    return f"step {step.index}: {changes} | step size {step.lr:.2f} | {measured} | {outcome}"


def _history(history: Sequence[Step]) -> str:
    if not history:
        return _tag("history", "No earlier steps.")
    return _tag("history", "\n".join(format_step(step) for step in history))


def _examples(
    traces: Sequence[Trace],
    index: int,
    scores: Sequence[float] = (),
    *,
    max_examples: int | None = None,
    maximize: bool = True,
) -> str:
    selected = list(range(len(traces)))
    if max_examples is not None and len(traces) > max_examples:
        if len(scores) == len(traces):
            sign = 1.0 if maximize else -1.0
            selected = sorted(selected, key=lambda k: sign * scores[k])[:max_examples]
        else:
            selected = selected[:max_examples]
    blocks = []
    for number in selected:
        trace = traces[number]
        parts = [_tag("task", trace.input)]
        if index > 0:
            parts.append(_tag("received", trace.received(index)))
        parts.append(_tag("output", trace.outputs[index]))
        blocks.append(f'<example index="{number}">\n' + "\n".join(parts) + "\n</example>")
    if len(selected) < len(traces):
        return (
            f'<examples shown="{len(selected)}" total="{len(traces)}">\n'
            + "\n".join(blocks)
            + "\n</examples>"
        )
    return "<examples>\n" + "\n".join(blocks) + "\n</examples>"


def _agent_block(agent: Agent, position: str | None = None) -> str:
    attributes = f' name="{agent.name}"'
    if position:
        attributes += f' position="{position}"'
    body = "\n".join(
        [_tag("role", agent.role), _tag("instructions", agent.instructions or "(empty)")]
    )
    return f"<agent{attributes}>\n{body}\n</agent>"


def _tag(name: str, content: str) -> str:
    return f"<{name}>\n{content}\n</{name}>"
