# Changelog

All notable changes to this project are documented here. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project uses [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.4.1] - 2026-12-06

### Added

- `Optimizer.evaluate(..., repeat_index=...)` for independent seeded hold-out and noise measurements on seeded cached objectives.
- Objective lifecycle hooks for external stateful and seeded objectives: checkpoint sidecar binding (`_bind_checkpoint` / `_unbind_checkpoint`) and repeat-slot measurement tracking (`_begin_measurement` / `_set_measurement_slot` / `_end_measurement`).
- `Result` run metadata fields (`repeats`, `screened`, `resumed`, `resumed_from_step`) for downstream telemetry and trajectory consumers.

## [0.4.0] - 2026-12-05

### Added

- Dual cost metering: `Evaluation.cost`, `Score.cost`, `Step.cost`, `Result.cost`, and `Optimizer.optimize(max_cost=...)` enforce hard external compute/token ceilings independently of LLM calls, persisted cleanly in v0.4 checkpoints (with v0.3 checkpoint backwards compatibility).
- Pre-spend refusal repair loop: `Evaluation.refused`, `Optimizer(..., max_repairs=...)`, and `Step.repairs` let zero-cost physics/schema gate refusals repair the candidate in place without decaying `lr`.
- Critic worst-`k` truncation (`Optimizer(..., max_examples=...)`) so large evaluation suites stay bounded in critic context.
- Instruction parsimony regularization (`Optimizer(..., length_penalty=...)`) to keep discovered prompts and symbolic laws concise.

## [0.3.0] - 2026-12-03

### Added

- `Optimizer(pipeline=...)` tunes the prompts of a pipeline you already have. The pipeline is a function that takes the instructions by agent name and one input and returns each stage's output. `Result.instructions` returns the tuned prompts in the same form.
- A pool of candidates. With per-input scores, `select="pareto"` (the default) sets aside every chain that another chain matches on all inputs and beats on one, and picks among the rest at random, in proportion to the inputs on which each has the top score. `select="best"` keeps the earlier behavior. `seed` makes the picks repeatable.
- `screen`: a candidate is first tried on the inputs its parent scores worst on, and dropped without a full measurement if it does no better there.
- `repeats` and `alpha`: every chain is measured several times, and a step is kept only when its gain passes an exact permutation test. `Step.p_value` records the result.
- `optimize(max_calls=...)` caps the model calls of a run, and `Result.calls` reports them.
- `optimize(checkpoint=...)` saves the run after every change and resumes from the file if it exists. A step that was proposed and not yet measured survives the restart.
- `Evaluation.scores` for per-input scores. `per_example` fills it in.
- `AnthropicLLM.input_tokens` and `output_tokens` add up token usage across calls.
- A fourth notebook: a campaign measured on noisy live traffic.
- A benchmark that runs gradchain, GEPA and TextGrad on the same tasks, with a results page, and a simulation of how often each noise setting keeps a step.
- Documentation for existing pipelines, the candidate pool, noise, budgets and resuming.

### Changed

- A rejected step now moves to the next most blamed agent at the same step size. The step size shrinks only after every agent has had a turn. This checks the critic's blame against the KPI.
- The critic's history is limited to the steps that led to the chain it is looking at.
- `Step` has new fields (`parent`, `p_value`) and a new field order. `Step.kpi_after` and `Step.delta` are `None` for a step that screening dropped. Build `Step` with keyword arguments.
- `Result` has a new required field, `calls`.
- `AnthropicLLM` leaves out an empty system prompt.

## [0.2.0] - 2026-11-09

### Added

- `Optimizer.evaluate()` to measure a chain without optimizing it, for hold-out sets and noise estimates.
- Example notebooks: a readability testbed, ticket routing against labeled data, and a marketing chain scored by a simulated audience. They run offline in the test suite.
- Documentation with diagrams: how gradchain works, writing objectives, and applications.

## [0.1.0] - 2026-11-08

### Added

- `Optimizer`: gradient descent on agent instructions toward a numeric KPI, with critiques propagated backward through the chain, blame-based or full updates, and a backtracking line search.
- `Agent`, `Trace` and `forward` for running a chain.
- `Evaluation`, `Score` and `per_example` for writing objectives.
- `AnthropicLLM`, an adapter for Claude with server-side refusal fallbacks.
- `Result.calibration()` to compare the critic's predicted KPI changes with the measured ones.
