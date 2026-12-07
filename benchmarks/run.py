"""Run optimizers on a task and save what each one found.

    uv run --with-requirements benchmarks/requirements.txt python -m benchmarks.run \\
        --task banking77 --systems baseline gradchain gepa textgrad --seeds 0 1 2

Every run writes one JSON file under ``benchmarks/results``. Finished runs are skipped,
so the command can be repeated after an interruption. ``--backend claude-code`` runs the
models through a Claude Code login when there is no API key.
"""

from __future__ import annotations

import argparse
import json
import threading
import time
from pathlib import Path

from benchmarks.claude_code import ClaudeCodeLLM
from benchmarks.systems import SYSTEMS
from benchmarks.tasks import accuracy, load, pipeline
from gradchain import AnthropicLLM, LLMError

RESULTS = Path(__file__).parent / "results"
TASK_MAX_TOKENS = 2048
FALLBACK = "claude-opus-5-5"


class Counted:
    """Counts the calls to a model.

    With ``lenient`` set, a reply the model declined or cut short counts as an empty
    answer, so one bad example cannot end a long run.
    """

    def __init__(self, llm: AnthropicLLM | ClaudeCodeLLM, *, lenient: bool = False) -> None:
        self.llm = llm
        self.lenient = lenient
        self.calls = 0
        self._lock = threading.Lock()

    def __call__(self, system: str, prompt: str, /) -> str:
        with self._lock:
            self.calls += 1
        try:
            return self.llm(system, prompt)
        except LLMError:
            if not self.lenient:
                raise
            return ""

    def usage(self) -> dict[str, int]:
        return {
            "calls": self.calls,
            "input_tokens": self.llm.input_tokens,
            "output_tokens": self.llm.output_tokens,
        }


def models(backend: str, task_model: str, optimizer_model: str) -> tuple[Counted, Counted]:
    """The model that runs the pipeline and the model the optimizers reason with.

    Both backends pass a request the optimizer's model declines on to a second model.
    The API picks that model itself. The Claude Code backend is told which one to use.
    """
    if backend == "claude-code":
        fallback = FALLBACK if optimizer_model != FALLBACK else "claude-sonnet-5-5"
        return (
            Counted(ClaudeCodeLLM(task_model), lenient=True),
            Counted(ClaudeCodeLLM(optimizer_model, fallback=fallback)),
        )
    import anthropic

    client = anthropic.Anthropic(max_retries=8)
    return (
        Counted(AnthropicLLM(task_model, max_tokens=TASK_MAX_TOKENS, client=client), lenient=True),
        Counted(AnthropicLLM(optimizer_model, client=client)),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--task", required=True, help="banking77 or bbh:<task>")
    parser.add_argument("--systems", nargs="+", choices=sorted(SYSTEMS), required=True)
    parser.add_argument("--seeds", nargs="+", type=int, default=[0])
    parser.add_argument("--budget", type=int, default=600, help="pipeline runs per optimizer")
    parser.add_argument("--backend", choices=["api", "claude-code"], default="api")
    parser.add_argument("--task-model", default="claude-haiku-5-5")
    parser.add_argument("--optimizer-model", default="claude-opus-5-5")
    parser.add_argument("--train", type=int, default=20)
    parser.add_argument("--val", type=int, default=20)
    parser.add_argument("--test", type=int, default=200)
    args = parser.parse_args()

    task = load(args.task, args.train, args.val, args.test)
    for system in args.systems:
        # The starting chain is the same for every seed, so it is measured once.
        for seed in args.seeds if system != "baseline" else [0]:
            path = RESULTS / args.task.replace(":", "-") / f"{system}-{seed}.json"
            if path.exists():
                print(f"{path} exists, skipping")
                continue
            llm, optimizer = models(args.backend, args.task_model, args.optimizer_model)
            started = time.monotonic()
            instructions = SYSTEMS[system](task, llm, optimizer, args.budget, seed)
            record = {
                "task": args.task,
                "system": system,
                "seed": seed,
                "backend": args.backend,
                "budget": args.budget,
                "examples": {"train": args.train, "val": args.val, "test": args.test},
                "seconds": round(time.monotonic() - started),
                # Usage while optimizing. The test run below is not part of it.
                "task_model": {"name": args.task_model, **llm.usage()},
                "optimizer_model": {"name": args.optimizer_model, **optimizer.usage()},
                "instructions": instructions,
            }
            record["test_accuracy"] = accuracy(pipeline(task, llm), instructions, task.test)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
            print(f"{args.task} {system} seed {seed}: test accuracy {record['test_accuracy']:.3f}")


if __name__ == "__main__":
    main()
