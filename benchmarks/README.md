# Benchmark

Runs gradchain, [GEPA](https://github.com/gepa-ai/gepa) and [TextGrad](https://github.com/zou-group/textgrad) on the same tasks. The protocol and the results are in [docs/benchmark.md](../docs/benchmark.md).

| File | What it holds |
|---|---|
| `tasks.py` | The tasks, the scorer and the pipeline every optimizer tunes |
| `systems.py` | One driver per optimizer |
| `run.py` | Runs optimizers on a task and saves one result file per run |
| `report.py` | Writes the result files into the results section of `docs/benchmark.md` |
| `claude_code.py` | A model backend for machines with a Claude Code login and no API key |
| `noise.py` | A simulation, with no model calls, of how often each noise setting keeps a step |
| `results/` | One JSON file per run: settings, usage, the instructions found, and test accuracy |
| `test_benchmarks.py` | Offline checks that every driver is wired to the shared pipeline |

## Run it

```bash
export ANTHROPIC_API_KEY=...
uv run --with-requirements benchmarks/requirements.txt python -m benchmarks.run \
    --task banking77 --systems baseline gradchain gepa textgrad --seeds 0 1 2
uv run python -m benchmarks.report
```

| Option | Default | Meaning |
|---|---|---|
| `--task` | required | `banking77`, or `bbh:<task>` for a BIG-Bench Hard task such as `bbh:geometric_shapes` |
| `--systems` | required | Any of `baseline`, `gradchain`, `gepa`, `textgrad` |
| `--seeds` | `0` | One run per seed and system |
| `--budget` | `600` | Pipeline runs each optimizer may spend |
| `--train`, `--val`, `--test` | `20`, `20`, `200` | Examples per split |
| `--task-model` | `claude-haiku-5-5` | Runs the pipeline |
| `--optimizer-model` | `claude-opus-5-5` | The model every optimizer reasons with |
| `--backend` | `api` | `api` uses `ANTHROPIC_API_KEY`. `claude-code` calls `claude -p` and needs only a Claude Code login |

The datasets are downloaded on first use into `benchmarks/data`, which git ignores. A finished run is skipped when the command is repeated. Delete its file under `results/` to run it again.

## Choosing BIG-Bench Hard tasks

A task is only informative if the task model has room to improve once it knows the answer format. A quick probe on 50 test examples, run through the Claude Code backend with `claude-haiku-5-5`, gave these accuracies. The starting chain scores 0% on all four, because it never answers in the expected format.

| Task | With the answer format spelled out |
|---|---|
| `bbh:dyck_languages` | 60% |
| `bbh:geometric_shapes` | 70% |
| `bbh:causal_judgement` | 70% |
| `bbh:object_counting` | 98% |

The first three leave room for an optimizer to do more than fix the format. `object_counting` does not, so it tells optimizers apart poorly with this model.

## Cost

A run with the defaults makes about 1,200 calls to the task model while it tunes and 400 more for the test set. The calls to the optimizer model differ by optimizer and are reported in every result file. Start with one seed and `--budget 200` to see what a run costs on your account.

## The Claude Code backend

`--backend claude-code` sends every model call through `claude -p`, Claude Code's headless mode. It needs no API key, and it is slower. Claude Code adds context of its own to every prompt: details of your environment and your `CLAUDE.md` files. The comparison between optimizers stays fair, because they all get the same additions, but the numbers are not what the bare API would give. The report marks such runs as preliminary.

## Tests

```bash
uv run --with-requirements benchmarks/requirements.txt pytest benchmarks
```

The tests replace Claude with a scripted model and check that every driver improves a toy task within its budget, and that TextGrad sends the same prompts as the shared pipeline.
