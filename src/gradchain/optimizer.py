"""The descent loop: pick a chain, backward, step, measure, then keep or drop the step."""

from __future__ import annotations

import logging
import math
import os
import random
import statistics
import threading
from collections.abc import Callable, Sequence
from concurrent.futures import Executor, ThreadPoolExecutor
from dataclasses import KW_ONLY, dataclass, field, replace
from pathlib import Path
from typing import Any, Literal, ParamSpec, TypeVar

from gradchain import _search, prompts
from gradchain._parsing import as_number, as_text, ask_json
from gradchain._state import Candidate, Gradient, State, Step
from gradchain.agent import Agent, Pipeline, Trace, check_chain, forward, run_pipeline
from gradchain.llm import LLM
from gradchain.objective import Evaluation, Objective

logger = logging.getLogger(__name__)

Update = Literal["all", "blame"]
Select = Literal["best", "pareto"]

_T = TypeVar("_T")
_P = ParamSpec("_P")


@dataclass(frozen=True)
class Result:
    """Outcome of an optimization run.

    Attributes:
        agents: The best chain found.
        kpi: Its KPI.
        initial_kpi: KPI of the chain the run started from.
        steps: Every attempted step, accepted or not.
        reached_target: Whether ``kpi`` met the target.
        calls: Model calls the run made, counted the way ``max_calls`` counts them.
    """

    agents: tuple[Agent, ...]
    kpi: float
    initial_kpi: float
    steps: tuple[Step, ...]
    reached_target: bool
    calls: int
    cost: float = 0.0
    repeats: int = 1
    screened: bool = False
    resumed: bool = field(default=False, compare=False)
    resumed_from_step: int = field(default=0, compare=False)

    @property
    def instructions(self) -> dict[str, str]:
        """The best chain's instructions by agent name, in the form a pipeline takes."""
        return {agent.name: agent.instructions for agent in self.agents}

    @property
    def improvement(self) -> float:
        """KPI change over the whole run."""
        return self.kpi - self.initial_kpi

    def calibration(self) -> float | None:
        """Correlation between predicted and measured KPI changes across steps.

        Values near 1 mean the critic's gradients point the right way and can be
        trusted with larger steps. ``None`` when there are too few measured steps, or
        no variation, to compute it.
        """
        pairs = [(step.expected_delta, step.delta) for step in self.steps if step.delta is not None]
        if len(pairs) < 2:
            return None
        try:
            return statistics.correlation(*zip(*pairs, strict=True))
        except statistics.StatisticsError:
            return None


class _BudgetError(Exception):
    """The run has used up ``max_calls``."""


class _Meter:
    """Counts calls from any thread and refuses the one that would exceed the limit."""

    def __init__(self, limit: int | None, used: int = 0) -> None:
        self.limit = limit
        self.used = used
        self._lock = threading.Lock()

    def wrap(self, call: Callable[_P, _T]) -> Callable[_P, _T]:
        def counted(*args: _P.args, **kwargs: _P.kwargs) -> _T:
            with self._lock:
                if self.limit is not None and self.used >= self.limit:
                    raise _BudgetError
                self.used += 1
            return call(*args, **kwargs)

        return counted


@dataclass(frozen=True)
class _Session:
    """The live parts of one run: the inputs, the threads and the counted calls."""

    inputs: tuple[str, ...]
    executor: Executor
    run: Callable[[tuple[Agent, ...], str], Trace]
    critic: LLM

    def forward(self, chain: tuple[Agent, ...], inputs: Sequence[str]) -> tuple[Trace, ...]:
        return tuple(self.executor.map(lambda task: self.run(chain, task), inputs))


@dataclass(frozen=True)
class Optimizer:
    """Gradient descent on agent instructions toward a KPI.

    Each step picks a chain to build on, asks the critic for a gradient per agent (from
    the last agent back to the first), rewrites the chosen agents' instructions within
    the step size, measures the candidate and keeps it only if the KPI improves. A
    rejected step is dropped, and the next one reuses the same gradients: first on the
    next most blamed agent, then with a smaller step size.

    Attributes:
        objective: Turns the traces of a forward pass into an ``Evaluation``.
        llm: Runs the agents and, unless ``critic`` is set, computes the gradients.
        critic: Computes gradients and rewrites instructions. Defaults to ``llm``.
        pipeline: An existing pipeline to optimize in place of the built-in chain. It
            takes the instructions by agent name and one input, and returns every
            agent's output in chain order. ``llm`` then serves only as the critic.
        target: Stop once the KPI reaches this value. ``None`` runs until the step
            budget, the call budget or the step size runs out.
        maximize: Direction of improvement.
        lr: Initial step size in (0, 1], the share of the instructions a step may
            rewrite. Every kept chain starts from this value.
        lr_decay: Factor applied to the step size once every agent has had a turn at
            the current size.
        min_lr: A chain is given up on when its step size falls below this value.
        update: ``"blame"`` updates one agent per step, starting with the one the
            critic blames most and moving to the next when a step is rejected, which
            checks the blame against the KPI. ``"all"`` updates every agent at once.
        select: ``"pareto"`` sets aside every chain that another chain matches on all
            inputs and beats on one, and picks among the rest at random, in proportion
            to the inputs on which each has the top score. It needs
            ``Evaluation.scores`` and otherwise acts like ``"best"``, which always
            builds on the chain with the best KPI.
        screen: Number of inputs a candidate is tried on first: the ones its parent
            scores worst on. A candidate that does no better there is dropped without a
            full measurement. ``0`` turns screening off. Needs ``Evaluation.scores``.
        tolerance: Minimum KPI improvement for a step to count.
        repeats: Number of times every chain is measured. The KPI is the mean, and
            with two or more a step must also pass a significance test. The test weighs
            every regrouping of the measurements, so values above 10 get slow.
        alpha: Significance level of that test: the chance of keeping a step that
            changed nothing.
        memory: Number of past steps shown to the critic.
        seed: Seed for the random picks of ``select="pareto"``.
        max_workers: Threads used to run inputs and rewrites in parallel.
        on_step: Called after every step, for logging.
    """

    objective: Objective
    llm: LLM
    _: KW_ONLY
    critic: LLM | None = None
    pipeline: Pipeline | None = None
    target: float | None = None
    maximize: bool = True
    lr: float = 0.3
    lr_decay: float = 0.5
    min_lr: float = 0.05
    update: Update = "blame"
    select: Select = "pareto"
    screen: int = 0
    tolerance: float = 0.0
    repeats: int = 1
    alpha: float = 0.05
    memory: int = 5
    max_examples: int | None = None
    length_penalty: float = 0.0
    max_repairs: int = 2
    seed: int = 0
    max_workers: int = 8
    on_step: Callable[[Step], None] | None = None

    def __post_init__(self) -> None:
        if not 0 < self.lr <= 1:
            raise ValueError(f"lr must be in (0, 1], got {self.lr}")
        if not 0 < self.lr_decay < 1:
            raise ValueError(f"lr_decay must be in (0, 1), got {self.lr_decay}")
        if not 0 < self.min_lr <= self.lr:
            raise ValueError(f"min_lr must be in (0, lr], got {self.min_lr}")
        if self.update not in ("all", "blame"):
            raise ValueError(f"update must be 'all' or 'blame', got {self.update!r}")
        if self.select not in ("best", "pareto"):
            raise ValueError(f"select must be 'best' or 'pareto', got {self.select!r}")
        if self.screen < 0:
            raise ValueError(f"screen must be non-negative, got {self.screen}")
        if self.tolerance < 0:
            raise ValueError(f"tolerance must be non-negative, got {self.tolerance}")
        if self.repeats < 1:
            raise ValueError(f"repeats must be at least 1, got {self.repeats}")
        if not 0 < self.alpha < 1:
            raise ValueError(f"alpha must be in (0, 1), got {self.alpha}")
        if self.repeats > 1 and 1 / math.comb(2 * self.repeats, self.repeats) > self.alpha:
            raise ValueError(
                f"{self.repeats} repeats can never reach alpha={self.alpha}: "
                "measure more often or raise alpha"
            )
        if self.memory < 0:
            raise ValueError(f"memory must be non-negative, got {self.memory}")
        if self.max_examples is not None and self.max_examples < 1:
            raise ValueError(f"max_examples must be at least 1, got {self.max_examples}")
        if not math.isfinite(self.length_penalty) or self.length_penalty < 0:
            raise ValueError(f"length_penalty must be non-negative, got {self.length_penalty}")
        if self.max_repairs < 0:
            raise ValueError(f"max_repairs must be non-negative, got {self.max_repairs}")
        if self.max_workers < 1:
            raise ValueError(f"max_workers must be at least 1, got {self.max_workers}")
        if self.target is not None and not math.isfinite(self.target):
            raise ValueError(f"target must be finite, got {self.target}")

    def optimize(
        self,
        agents: Sequence[Agent],
        inputs: Sequence[str],
        *,
        steps: int = 20,
        max_calls: int | None = None,
        max_cost: float | None = None,
        checkpoint: str | os.PathLike[str] | None = None,
    ) -> Result:
        """Optimize ``agents`` on ``inputs``.

        Args:
            agents: The chain to start from.
            inputs: The tasks every chain is measured on.
            steps: Most steps the run may take. A resumed run counts the steps it took
                before.
            max_calls: Most model calls the run may make: one per agent run and one per
                critic request, or one per input when a ``pipeline`` is set. Calls made
                inside the objective are not counted. The run stops before the call
                that would exceed the budget and returns the best chain so far.
            max_cost: Maximum cumulative external objective cost (from ``Evaluation.cost``,
                such as simulation tokens or dollars). The run stops before starting a
                new step once spent cost reaches ``max_cost``.
            checkpoint: File that stores the run after every change. If it exists the
                run continues from it, so a restarted process picks up where it stopped.
                Objectives that implement checkpoint-bound sidecar hooks automatically
                persist their sidecar state alongside this file unless an explicit
                ``state_path`` was set.
        """
        chain = _checked(agents, inputs)
        if steps < 0:
            raise ValueError(f"steps must be non-negative, got {steps}")
        if max_cost is not None and (not math.isfinite(max_cost) or max_cost < 0):
            raise ValueError(f"max_cost must be finite and non-negative, got {max_cost}")
        if self.screen >= len(inputs):
            raise ValueError(f"screen must be below the number of inputs, got {self.screen}")
        path = None if checkpoint is None else Path(checkpoint)
        state = State.load(path) if path is not None and path.exists() else None
        resumed = state is not None
        resumed_from_step = len(state.steps) if state is not None else 0
        meter = _Meter(max_calls, used=0 if state is None else state.calls)

        bind_checkpoint: Any = (
            getattr(self.objective, "_bind_checkpoint", None) if path is not None else None
        )
        unbind_checkpoint: Any = (
            getattr(self.objective, "_unbind_checkpoint", None) if path is not None else None
        )
        bound_objective_state = bool(bind_checkpoint(path)) if callable(bind_checkpoint) else False

        try:
            with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
                session = self._session(inputs, executor, meter)
                try:
                    if state is None:
                        initial = self._measure(session, chain)
                        state = State(pool=[initial], cost=initial.evaluation.cost)
                except _BudgetError:
                    raise ValueError(
                        f"max_calls={max_calls} is too small to measure the starting chain"
                    ) from None
                start = state.pool[0]
                if (start.agents, [trace.input for trace in start.traces]) != (chain, list(inputs)):
                    raise ValueError(f"{path} was saved for a different chain or different inputs")
                if self.screen and not start.evaluation.scores:
                    raise ValueError(
                        "screen needs per-input scores: build the objective with per_example, "
                        "or return Evaluation(scores=...)"
                    )
                logger.info("initial KPI %.6g", start.evaluation.kpi)

                # Saved after every change, so a killed process loses at most one measurement.
                _save(state, meter, path)
                try:
                    while len(state.steps) < steps and not self._reached(self._best(state)):
                        if state.pending is None:
                            if max_cost is not None and state.cost >= max_cost:
                                logger.info(
                                    "max_cost %.6g reached (spent %.6g), stopping",
                                    max_cost,
                                    state.cost,
                                )
                                break
                            parent = self._select(state)
                            if parent is None:
                                logger.info("no chain has step size left, stopping")
                                break
                            state.pending = self._propose(session, state, parent)
                            _save(state, meter, path)
                        step = self._settle(session, state, state.pending, max_cost=max_cost)
                        _save(state, meter, path)
                        logger.info(
                            "step %d: %s, KPI %.6g -> %s, %s",
                            step.index,
                            ", ".join(step.updated),
                            step.kpi_before,
                            "screened out" if step.kpi_after is None else f"{step.kpi_after:.6g}",
                            "accepted" if step.accepted else "rejected",
                        )
                        if self.on_step is not None:
                            self.on_step(step)
                except _BudgetError:
                    logger.info("max_calls reached, stopping")
                finally:
                    _save(state, meter, path)
        finally:
            if bound_objective_state and callable(unbind_checkpoint):
                unbind_checkpoint()

        best = self._best(state)
        return Result(
            agents=best.agents,
            kpi=best.evaluation.kpi,
            initial_kpi=start.evaluation.kpi,
            steps=tuple(state.steps),
            reached_target=self._reached(best),
            calls=meter.used,
            cost=state.cost,
            repeats=self.repeats,
            screened=self.screen > 0,
            resumed=resumed,
            resumed_from_step=resumed_from_step,
        )

    def evaluate(
        self,
        agents: Sequence[Agent],
        inputs: Sequence[str],
        *,
        repeat_index: int = 0,
    ) -> Evaluation:
        """Measure ``agents`` on ``inputs`` once, without changing them.

        Use it to check a result on held-out inputs, or to estimate the KPI's noise by
        measuring the same chain several times (pass ``repeat_index=i`` for seeded
        cached objectives so each call draws an independent sample).
        """
        if repeat_index < 0:
            raise ValueError(f"repeat_index must be non-negative, got {repeat_index}")
        chain = _checked(agents, inputs)
        set_slot: Any = getattr(self.objective, "_set_measurement_slot", None)
        with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
            session = self._session(inputs, executor, _Meter(None))
            traces = session.forward(chain, session.inputs)
            if callable(set_slot):
                set_slot(repeat_index)
            try:
                return self._score(traces)
            finally:
                if callable(set_slot):
                    set_slot(0)

    def _session(self, inputs: Sequence[str], executor: Executor, meter: _Meter) -> _Session:
        if self.pipeline is None:
            llm = meter.wrap(self.llm)

            def run(chain: tuple[Agent, ...], task: str) -> Trace:
                return forward(chain, task, llm)
        else:
            pipeline = meter.wrap(self.pipeline)

            def run(chain: tuple[Agent, ...], task: str) -> Trace:
                return run_pipeline(pipeline, chain, task)

        return _Session(tuple(inputs), executor, run, meter.wrap(self.critic or self.llm))

    def _measure(
        self, session: _Session, chain: tuple[Agent, ...], origin: int | None = None
    ) -> Candidate:
        """Measure ``chain`` on every input, ``repeats`` times over."""
        size = len(session.inputs)
        traces = session.forward(chain, session.inputs * self.repeats)
        batches = [traces[start : start + size] for start in range(0, len(traces), size)]
        begin_meas: Any = getattr(self.objective, "_begin_measurement", None)
        set_slot: Any = getattr(self.objective, "_set_measurement_slot", None)
        end_meas: Any = getattr(self.objective, "_end_measurement", None)
        if callable(begin_meas):
            begin_meas(self.repeats)
        completed = False
        try:
            evaluations: list[Evaluation] = []
            for slot, batch in enumerate(batches):
                if callable(set_slot):
                    set_slot(slot)
                evaluations.append(self._score(batch))
            completed = True
        finally:
            try:
                if callable(end_meas):
                    end_meas(completed)
            finally:
                if callable(set_slot):
                    set_slot(0)
        # The critic reads one measurement in full: the one with the median KPI.
        typical = sorted(range(self.repeats), key=lambda k: evaluations[k].kpi)[self.repeats // 2]
        return Candidate(
            agents=chain,
            traces=batches[typical],
            evaluation=Evaluation(
                kpi=statistics.fmean(evaluation.kpi for evaluation in evaluations),
                feedback=evaluations[typical].feedback,
                scores=tuple(
                    statistics.fmean(column)
                    for column in zip(
                        *(evaluation.scores for evaluation in evaluations), strict=True
                    )
                ),
                cost=sum(evaluation.cost for evaluation in evaluations),
                refused=any(evaluation.refused for evaluation in evaluations),
            ),
            samples=tuple(evaluation.kpi for evaluation in evaluations),
            origin=origin,
        )

    def _score(self, traces: Sequence[Trace]) -> Evaluation:
        evaluation = self.objective(traces)
        if not math.isfinite(evaluation.kpi):
            raise ValueError(f"objective returned a non-finite KPI: {evaluation.kpi}")
        if not math.isfinite(evaluation.cost) or evaluation.cost < 0:
            raise ValueError(f"objective returned an invalid cost: {evaluation.cost}")
        if evaluation.scores and len(evaluation.scores) != len(traces):
            raise ValueError(
                f"objective returned {len(evaluation.scores)} scores for {len(traces)} inputs"
            )
        return evaluation

    def _select(self, state: State) -> Candidate | None:
        """The chain the next step starts from, or ``None`` when none has step size left."""
        vectors = [self._vector(candidate) for candidate in state.pool]
        ready = [k for k in _search.front(vectors) if self._plan(state.pool[k])[1] >= self.min_lr]
        if not ready:
            return None
        rng = random.Random(f"{self.seed}:{len(state.steps)}")
        return state.pool[ready[_search.pick([vectors[k] for k in ready], rng)]]

    def _vector(self, candidate: Candidate) -> tuple[float, ...]:
        """What chains are compared on: the per-input scores, or the KPI alone."""
        scores = candidate.evaluation.scores if self.select == "pareto" else ()
        return tuple(self._sign * score for score in scores or (candidate.evaluation.kpi,))

    def _plan(self, candidate: Candidate) -> tuple[int, float]:
        """The blame rank and the step size of the chain's next step.

        Every agent gets a turn at one step size, most blamed first, before it shrinks.
        """
        turns = len(candidate.agents) if self.update == "blame" else 1
        level, rank = divmod(candidate.proposals, turns)
        return rank, self.lr * self.lr_decay**level

    def _propose(self, session: _Session, state: State, parent: Candidate) -> Step:
        """Rewrite the instructions of the agents the next step from ``parent`` updates."""
        history = _lineage(state.steps, parent.origin)
        if not parent.gradients:
            parent.gradients = self._backward(session, parent, history)
        gradients = parent.gradients
        rank, lr = self._plan(parent)
        if self.update == "all":
            chosen: tuple[int, ...] = tuple(range(len(gradients)))
        else:
            # Most blamed first. On equal blame the later agent wins: it is closer to the KPI.
            order = sorted(
                range(len(gradients)), key=lambda k: (gradients[k].blame, k), reverse=True
            )
            chosen = (order[rank],)

        def rewrite(index: int) -> tuple[str, str]:
            agent = parent.agents[index]
            own = _last([step for step in history if agent.name in step.updated], self.memory)
            prompt = prompts.step_prompt(agent, gradients[index].instructions, lr, own)
            data = ask_json(session.critic, prompts.STEP_SYSTEM, prompt, ("instructions",))
            return as_text(data, "instructions"), as_text(data, "summary") or "no summary"

        rewrites = list(session.executor.map(rewrite, chosen))
        agents = list(parent.agents)
        for index, (instructions, _) in zip(chosen, rewrites, strict=True):
            agents[index] = replace(agents[index], instructions=instructions)
        parent.proposals += 1
        return Step(
            index=len(state.steps),
            parent=parent.origin,
            agents=tuple(agents),
            updated=tuple(parent.agents[index].name for index in chosen),
            summaries=tuple(summary for _, summary in rewrites),
            lr=lr,
            expected_delta=sum(gradients[index].expected_delta for index in chosen),
            kpi_before=parent.evaluation.kpi,
        )

    def _backward(
        self, session: _Session, candidate: Candidate, history: Sequence[Step]
    ) -> tuple[Gradient, ...]:
        chain = candidate.agents
        goal = prompts.describe_goal(candidate.evaluation.kpi, self.target, self.maximize)
        recent = _last(history, self.memory)
        gradients: list[Gradient] = []
        downstream: str | None = None
        for index in reversed(range(len(chain))):
            prompt = prompts.backward_prompt(
                chain,
                index,
                candidate.traces,
                candidate.evaluation,
                goal,
                downstream,
                recent,
                max_examples=self.max_examples,
                maximize=self.maximize,
            )
            data = ask_json(
                session.critic, prompts.BACKWARD_SYSTEM, prompt, ("instructions_gradient",)
            )
            gradient = Gradient(
                agent=chain[index].name,
                instructions=as_text(data, "instructions_gradient"),
                upstream=as_text(data, "input_gradient") if index > 0 else "",
                blame=min(max(as_number(data, "blame", 1 / len(chain)), 0.0), 1.0),
                expected_delta=as_number(data, "expected_delta", 0.0),
            )
            gradients.append(gradient)
            downstream = gradient.upstream
        return tuple(reversed(gradients))

    def _settle(
        self,
        session: _Session,
        state: State,
        pending: Step,
        *,
        max_cost: float | None = None,
    ) -> Step:
        """Measure a proposed step and keep its chain if it beats the chain it came from."""
        parent = next(candidate for candidate in state.pool if candidate.origin == pending.parent)
        step = pending
        passed, screen_cost = self._passes_screen(session, parent, pending.agents)
        step_cost = screen_cost
        state.cost += screen_cost
        if passed:
            current_agents = pending.agents
            current_summaries = pending.summaries
            candidate = self._measure(session, current_agents, origin=pending.index)
            step_cost += candidate.evaluation.cost
            state.cost += candidate.evaluation.cost
            repairs = 0
            while (
                candidate.evaluation.refused
                and repairs < self.max_repairs
                and (max_cost is None or state.cost < max_cost)
            ):
                repairs += 1
                current_agents, current_summaries = self._repair(
                    session,
                    current_agents,
                    pending.updated,
                    candidate.evaluation.feedback,
                    _lineage(state.steps, parent.origin),
                )
                candidate = self._measure(session, current_agents, origin=pending.index)
                step_cost += candidate.evaluation.cost
                state.cost += candidate.evaluation.cost
            if candidate.evaluation.refused:
                step = replace(
                    pending,
                    agents=current_agents,
                    summaries=current_summaries,
                    kpi_after=candidate.evaluation.kpi,
                    accepted=False,
                    cost=step_cost,
                    refused=True,
                    repairs=repairs,
                )
            else:
                kpi = candidate.evaluation.kpi
                p_value = self._p_value(parent, candidate)
                gain = self._regularized(kpi, candidate.agents) - self._regularized(
                    parent.evaluation.kpi, parent.agents
                )
                accepted = gain > self.tolerance and (p_value is None or p_value <= self.alpha)
                step = replace(
                    pending,
                    agents=current_agents,
                    summaries=current_summaries,
                    kpi_after=kpi,
                    p_value=p_value,
                    accepted=accepted,
                    cost=step_cost,
                    refused=False,
                    repairs=repairs,
                )
                if accepted:
                    state.pool.append(candidate)
        else:
            step = replace(pending, cost=step_cost)
        state.steps.append(step)
        state.pending = None
        return step

    def _repair(
        self,
        session: _Session,
        agents: tuple[Agent, ...],
        updated_names: tuple[str, ...],
        refusal_feedback: str,
        history: Sequence[Step],
    ) -> tuple[tuple[Agent, ...], tuple[str, ...]]:
        """Repair agents whose output was refused by a pre-spend gate without shrinking lr."""
        index_by_name = {agent.name: idx for idx, agent in enumerate(agents)}
        chosen = tuple(index_by_name[name] for name in updated_names)
        gradient = (
            "A free pre-spend validation gate refused the candidate before running the evaluation. "
            "Fix the instructions so every output satisfies the validator's schema and physical "
            f"constraints.\n\nGate refusal:\n{refusal_feedback}"
        )

        def rewrite(index: int) -> tuple[str, str]:
            agent = agents[index]
            own = _last([step for step in history if agent.name in step.updated], self.memory)
            prompt = prompts.step_prompt(agent, gradient, 1.0, own)
            data = ask_json(session.critic, prompts.STEP_SYSTEM, prompt, ("instructions",))
            return as_text(data, "instructions"), as_text(data, "summary") or "gate repair"

        rewrites = list(session.executor.map(rewrite, chosen))
        repaired = list(agents)
        for index, (instructions, _) in zip(chosen, rewrites, strict=True):
            repaired[index] = replace(repaired[index], instructions=instructions)
        return tuple(repaired), tuple(summary for _, summary in rewrites)

    def _passes_screen(
        self, session: _Session, parent: Candidate, chain: tuple[Agent, ...]
    ) -> tuple[bool, float]:
        """Whether ``chain`` beats its parent on the inputs the parent scores worst on."""
        if not self.screen:
            return True, 0.0
        scores = parent.evaluation.scores
        hardest = sorted(range(len(scores)), key=lambda k: self._sign * scores[k])[: self.screen]
        traces = session.forward(chain, [session.inputs[k] for k in hardest])
        before = statistics.fmean(scores[k] for k in hardest)
        evaluation = self._score(traces)
        if evaluation.refused:
            return True, evaluation.cost
        return self._gain(statistics.fmean(evaluation.scores), before) > 0, evaluation.cost

    def _p_value(self, parent: Candidate, candidate: Candidate) -> float | None:
        if self.repeats < 2:
            return None
        return _search.p_value(
            [self._sign * sample for sample in parent.samples],
            [self._sign * sample for sample in candidate.samples],
        )

    def _best(self, state: State) -> Candidate:
        return max(
            state.pool,
            key=lambda candidate: self._regularized(candidate.evaluation.kpi, candidate.agents),
        )

    def _regularized(self, kpi: float, chain: Sequence[Agent]) -> float:
        penalty = self.length_penalty * sum(len(agent.instructions) for agent in chain)
        return self._sign * kpi - penalty

    def _reached(self, candidate: Candidate) -> bool:
        return self.target is not None and self._gain(candidate.evaluation.kpi, self.target) >= 0

    def _gain(self, new: float, old: float) -> float:
        return self._sign * (new - old)

    @property
    def _sign(self) -> float:
        return 1.0 if self.maximize else -1.0


def _checked(agents: Sequence[Agent], inputs: Sequence[str]) -> tuple[Agent, ...]:
    chain = tuple(agents)
    check_chain(chain)
    if not inputs:
        raise ValueError("inputs must not be empty")
    return chain


def _save(state: State, meter: _Meter, path: Path | None) -> None:
    state.calls = meter.used
    if path is not None:
        state.save(path)


def _lineage(steps: Sequence[Step], origin: int | None) -> list[Step]:
    """The steps that led to a chain, with the rejected attempts made along the way."""
    path = {origin}
    while origin is not None:
        origin = steps[origin].parent
        path.add(origin)
    return [
        step for step in steps if step.parent in path and (step.index in path or not step.accepted)
    ]


def _last(items: Sequence[_T], count: int) -> list[_T]:
    """The last ``count`` items; ``items[-0:]`` would return everything."""
    return list(items[-count:]) if count > 0 else []
