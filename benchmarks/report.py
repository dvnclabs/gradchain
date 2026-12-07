"""Write the saved runs into the results section of docs/benchmark.md.

uv run python -m benchmarks.report
"""

from __future__ import annotations

import json
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any

RESULTS = Path(__file__).parent / "results"
PAGE = Path(__file__).parents[1] / "docs" / "benchmark.md"
START, END = "<!-- results:start -->", "<!-- results:end -->"
NAMES = {
    "baseline": "Starting chain",
    "gradchain": "gradchain",
    "gepa": "GEPA",
    "textgrad": "TextGrad",
}

PRELIMINARY = (
    "\n**Preliminary.** These runs went through Claude Code's headless mode, which adds context "
    "of its own to every prompt. Runs through the API will replace them."
)

Record = dict[str, Any]


def row(system: str, runs: list[Record]) -> str:
    scores = [100 * run["test_accuracy"] for run in runs]
    accuracy = f"{statistics.fmean(scores):.1f}%"
    if len(scores) > 1:
        accuracy += f" ± {statistics.stdev(scores):.1f}"
    if system == "baseline":
        return f"| {NAMES[system]} | | {accuracy} | | | |"
    optimizer = [run["optimizer_model"] for run in runs]
    runs_used = statistics.fmean(
        run["task_model"]["calls"] / len(run["instructions"]) for run in runs
    )
    calls = statistics.fmean(model["calls"] for model in optimizer)
    tokens = statistics.fmean(model["input_tokens"] + model["output_tokens"] for model in optimizer)
    cells = [f"{len(runs)}", accuracy, f"{runs_used:.0f}", f"{calls:.0f}", f"{tokens / 1000:.0f}k"]
    return f"| {NAMES[system]} | {' | '.join(cells)} |"


def section(task: str, records: list[Record]) -> str:
    by_system: dict[str, list[Record]] = defaultdict(list)
    for record in records:
        by_system[record["system"]].append(record)
    tuned = [record for record in records if record["system"] != "baseline"] or records
    first = tuned[0]
    lines = [
        f"### {task}",
        "",
        f"{first['task_model']['name']} runs the pipeline and {first['optimizer_model']['name']} "
        f"is the optimizers' model. Each optimizer gets {first['examples']['train']} training "
        f"and {first['examples']['val']} validation examples and a budget of {first['budget']} "
        f"pipeline runs. Accuracy is measured on {first['examples']['test']} held-out examples "
        "and averaged over the seeds, with the standard deviation after the ± sign.",
        *([PRELIMINARY] if first.get("backend") == "claude-code" else []),
        "",
        "| System | Seeds | Test accuracy | Pipeline runs | Optimizer calls | Optimizer tokens |",
        "|---|---|---|---|---|---|",
        *(row(system, by_system[system]) for system in NAMES if system in by_system),
    ]
    return "\n".join(lines)


def results() -> str:
    by_task: dict[str, list[Record]] = defaultdict(list)
    for path in sorted(RESULTS.glob("*/*.json")):
        record = json.loads(path.read_text(encoding="utf-8"))
        by_task[record["task"]].append(record)
    if not by_task:
        return "No runs have been published yet."
    return "\n\n".join(section(task, records) for task, records in by_task.items())


def main() -> None:
    page = PAGE.read_text(encoding="utf-8")
    head, _, rest = page.partition(START)
    _, _, tail = rest.partition(END)
    PAGE.write_text(f"{head}{START}\n{results()}\n{END}{tail}", encoding="utf-8")
    print(f"updated {PAGE}")


if __name__ == "__main__":
    main()
