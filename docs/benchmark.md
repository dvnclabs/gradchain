# Benchmark

This page compares gradchain with [GEPA](https://github.com/gepa-ai/gepa) and [TextGrad](https://github.com/zou-group/textgrad). All three tune the same pipeline, on the same examples, with the same models and the same budget. The code is in [benchmarks](../benchmarks), and every number below comes from a result file in [benchmarks/results](../benchmarks/results).

## Protocol

```mermaid
flowchart LR
    subgraph data ["One task"]
        TR[Training examples]
        VA[Validation examples]
        TE[Held-out test examples]
    end
    TR --> O
    VA --> O
    subgraph O ["Optimizer, within a budget of pipeline runs"]
        G[gradchain]
        P[GEPA]
        X[TextGrad]
    end
    O -- "tuned instructions" --> E["Run the pipeline<br/>on the test examples"]
    TE --> E
    E --> A[Test accuracy]
```

**The pipeline.** A chain of two model calls. The first stage reads the task. The second stage reads the task and the first stage's output, and its reply is the answer. Each stage's system prompt is the text being tuned. Every optimizer starts from the same short prompts.

**The tasks.**

| Task | What it is | Starting chain |
|---|---|---|
| `banking77` | Customer messages to a bank, each labeled with one of 77 intents ([Casanueva et al., 2020](https://arxiv.org/abs/2003.04807), CC BY 4.0). The input lists the intents. | `triage`: "Summarize what the customer needs." `router`: "Pick the best intent." |
| `bbh:<task>` | One task of BIG-Bench Hard ([Suzgun et al., 2022](https://arxiv.org/abs/2210.09261), MIT) | `reasoner`: "Think through the problem step by step." `answerer`: "Give the final answer." |

**Scoring.** An answer is correct when it equals the label, ignoring case and surrounding space. The starting prompts say nothing about the answer format, so the starting chain scores low and an optimizer has to learn the format from feedback before it can learn anything else. The feedback for a wrong answer names the expected label and quotes the answer given.

**The data.** A fixed shuffle splits every task once, and all optimizers and seeds use the same split. An optimizer may use the training and validation examples in any way it likes. The test examples are only used to score the instructions it returns.

**The budget.** Every optimizer may run the pipeline the same number of times while it tunes. Test runs are not counted.

**The models.** One model runs the pipeline and another, stronger one serves every optimizer for its own reasoning: gradients, reflection and rewrites.

**How each optimizer is run.** Each one keeps its defaults and follows its documentation.

| Optimizer | Version | How it uses the examples | How the budget is applied |
|---|---|---|---|
| gradchain | this repository | Measures every candidate on the training and validation examples together | `steps` is set so that the measurements add up to the budget. It stops early once it answers all of those examples correctly |
| GEPA | 0.1.4 | Reflects on minibatches of three training examples and keeps its candidate pool on the validation examples | `max_metric_calls` is the budget. GEPA finishes the minibatch it has started, so it can go over by a few runs |
| TextGrad | 0.1.8 | Backpropagates a minibatch of three training examples per iteration, and reverts the step if validation accuracy drops, as in its authors' prompt optimization script. A step whose reply from the optimizer model TextGrad cannot read is skipped | The number of iterations is set so that minibatches and validation runs add up to the budget |

## Results

<!-- results:start -->
### banking77

claude-haiku-5-5 runs the pipeline and claude-sonnet-5-5 is the optimizers' model. Each optimizer gets 10 training and 10 validation examples and a budget of 200 pipeline runs. Accuracy is measured on 200 held-out examples and averaged over the seeds, with the standard deviation after the ± sign.

**Preliminary.** These runs went through Claude Code's headless mode, which adds context of its own to every prompt. Runs through the API will replace them.

| System | Seeds | Test accuracy | Pipeline runs | Optimizer calls | Optimizer tokens |
|---|---|---|---|---|---|
| Starting chain | | 13.0% | | | |
| gradchain | 3 | 72.0% ± 1.7 | 100 | 9 | 113k |
| GEPA | 3 | 63.2% ± 10.5 | 200 | 5 | 33k |
| TextGrad | 3 | 67.8% ± 4.3 | 192 | 196 | 970k |

### bbh:geometric_shapes

claude-haiku-5-5 runs the pipeline and claude-sonnet-5-5 is the optimizers' model. Each optimizer gets 10 training and 10 validation examples and a budget of 200 pipeline runs. Accuracy is measured on 200 held-out examples and averaged over the seeds, with the standard deviation after the ± sign.

**Preliminary.** These runs went through Claude Code's headless mode, which adds context of its own to every prompt. Runs through the API will replace them.

| System | Seeds | Test accuracy | Pipeline runs | Optimizer calls | Optimizer tokens |
|---|---|---|---|---|---|
| Starting chain | | 0.0% | | | |
| gradchain | 3 | 85.0% ± 4.0 | 47 | 4 | 35k |
| GEPA | 3 | 78.5% ± 0.5 | 200 | 2 | 8k |
| TextGrad | 3 | 78.5% ± 0.5 | 192 | 196 | 818k |
<!-- results:end -->

### What the results show

- **Same range, fewer pipeline runs.** gradchain has the highest mean accuracy on both tasks. It stopped early in every run, once it answered all 20 of its training and validation examples correctly, after 40 to 160 of the 200 pipeline runs it was allowed. GEPA and TextGrad used the full budget.
- **The margins are small.** On geometric shapes GEPA and TextGrad both end at 78.5% and gradchain at 85.0%. On Banking77 the three optimizers end within nine points of each other and their spreads overlap. One GEPA seed ended at 51%: in that run it rewrote the first stage only, and the budget ran out before it reached the second.
- **Cost differs more than accuracy.** Per run, TextGrad made 196 calls to the optimizer model, gradchain 3 to 13 and GEPA 2 to 9.
- **What this supports.** At this small scale gradchain is in the same range as GEPA and TextGrad and spends fewer pipeline runs. Three runs per row on 200 test examples are too few to rank the optimizers on accuracy.

## Reading the numbers

- **Small test sets.** With 200 test examples, one run's accuracy carries about 3 points of sampling noise. Differences of that size between optimizers mean little.
- **Bare starting prompts.** A large part of every optimizer's gain is learning the answer format. Starting from a tuned prompt would shrink all the gains.
- **One pipeline shape.** Every task uses a chain of two stages. Results on single prompts, deeper chains or pipelines with tools may differ.
- **Defaults.** No optimizer was tuned for these tasks, gradchain included.
- **Who ran it.** The harness was written for this repository, by the people who wrote gradchain. The drivers for GEPA and TextGrad are short and meant to be checked: see [systems.py](../benchmarks/systems.py), and open an issue if one of them misuses its library.
- **Columns.** "Seeds" is the number of runs behind a row. "Pipeline runs" is what an optimizer spent out of its budget. "Optimizer calls" and "Optimizer tokens" are the calls it made to the stronger model, and the tokens those calls read and wrote.

## Reproduce

```bash
git clone https://github.com/dvnclabs/gradchain && cd gradchain
export ANTHROPIC_API_KEY=...
uv run --with-requirements benchmarks/requirements.txt python -m benchmarks.run \
    --task banking77 --systems baseline gradchain gepa textgrad --seeds 0 1 2
uv run python -m benchmarks.report
```

Finished runs are skipped, so the first command can be repeated after an interruption. Delete a file under `benchmarks/results` to run it again. [benchmarks/README.md](../benchmarks/README.md) lists the options.
