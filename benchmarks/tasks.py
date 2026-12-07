"""The tasks every optimizer runs on, and the pipeline they all tune."""

from __future__ import annotations

import csv
import json
import random
import statistics
import urllib.request
from collections.abc import Iterable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

from gradchain import LLM, Agent, Pipeline, Score, prompts

DATA = Path(__file__).parent / "data"
BANKING77 = (
    "https://raw.githubusercontent.com/PolyAI-LDN/task-specific-datasets/master/"
    "banking_data/{split}.csv"
)
BBH = "https://raw.githubusercontent.com/suzgunmirac/BIG-Bench-Hard/main/bbh/{name}.json"
WORKERS = 8


@dataclass(frozen=True)
class Example:
    input: str
    target: str


@dataclass(frozen=True)
class Task:
    """A dataset and the chain every optimizer starts from.

    Attributes:
        name: Task name.
        agents: The starting chain. An agent's instructions are its whole system prompt.
        train: Examples an optimizer may learn from.
        val: Examples an optimizer may use to choose between candidates.
        test: Held-out examples. Only finished chains run on them.
    """

    name: str
    agents: tuple[Agent, ...]
    train: tuple[Example, ...]
    val: tuple[Example, ...]
    test: tuple[Example, ...]

    @property
    def seed(self) -> dict[str, str]:
        """The starting instructions by agent name."""
        return {agent.name: agent.instructions for agent in self.agents}


def score(example: Example, output: str) -> Score:
    """Exact match, ignoring case and surrounding space. The feedback names the expected answer."""
    answer = output.strip()
    if answer.casefold() == example.target.casefold():
        return Score(1.0, "correct")
    return Score(0.0, f"expected {example.target!r}, got {answer[:80]!r}")


def pipeline(task: Task, llm: LLM) -> Pipeline:
    """The system under optimization: one model call per agent, in order.

    Each agent's instructions are its system prompt. Agents after the first read the task
    and the previous agent's output.
    """

    def run(instructions: Mapping[str, str], task_input: str) -> list[str]:
        outputs: list[str] = []
        for agent in task.agents:
            previous = outputs[-1] if outputs else None
            prompt = prompts.forward_prompt(task_input, previous)
            outputs.append(llm(instructions[agent.name], prompt))
        return outputs

    return run


def accuracy(run: Pipeline, instructions: Mapping[str, str], examples: Sequence[Example]) -> float:
    """Mean score of the pipeline's final outputs on ``examples``."""
    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        outputs = pool.map(lambda example: run(instructions, example.input)[-1], examples)
        return statistics.fmean(
            score(example, output).value for example, output in zip(examples, outputs, strict=True)
        )


def load(name: str, train: int = 20, val: int = 20, test: int = 200) -> Task:
    """Load ``banking77`` or ``bbh:<task>`` with a fixed split, downloading it on first use."""
    if name == "banking77":
        agents, pool, held_out = _banking77()
    elif name.startswith("bbh:"):
        agents, pool, held_out = _bbh(name.removeprefix("bbh:"))
    else:
        raise ValueError(f"unknown task {name!r}: use 'banking77' or 'bbh:<task>'")
    if len(pool) < train + val or len(held_out) < test:
        raise ValueError(f"{name} has too few examples for a {train}/{val}/{test} split")
    return Task(
        name,
        agents,
        train=tuple(pool[:train]),
        val=tuple(pool[train : train + val]),
        test=tuple(held_out[:test]),
    )


def _banking77() -> tuple[tuple[Agent, ...], list[Example], list[Example]]:
    """Customer messages to a bank, each labeled with one of 77 intents (CC BY 4.0)."""
    rows = {split: _rows(split) for split in ("train", "test")}
    intents = ", ".join(sorted({intent for _, intent in rows["train"]}))
    examples = {
        split: _shuffled(
            Example(f"Message: {text}\n\nIntents: {intents}", intent) for text, intent in pairs
        )
        for split, pairs in rows.items()
    }
    agents = (
        Agent(
            "triage",
            "First stage. Reads the customer's message and notes what they need.",
            "Summarize what the customer needs.",
        ),
        Agent(
            "router",
            "Final stage. Names the intent that fits the message.",
            "Pick the best intent.",
        ),
    )
    return agents, examples["train"], examples["test"]


def _bbh(name: str) -> tuple[tuple[Agent, ...], list[Example], list[Example]]:
    """One task of BIG-Bench Hard (MIT). The examples left after the split are the test set."""
    path = _fetch(BBH.format(name=name), f"bbh-{name}.json")
    items = json.loads(path.read_text(encoding="utf-8"))["examples"]
    examples = _shuffled(Example(item["input"], item["target"]) for item in items)
    agents = (
        Agent(
            "reasoner",
            "First stage. Works through the problem.",
            "Think through the problem step by step.",
        ),
        Agent(
            "answerer",
            "Final stage. States the answer.",
            "Give the final answer.",
        ),
    )
    return agents, examples[:50], examples[50:]


def _rows(split: str) -> list[tuple[str, str]]:
    path = _fetch(BANKING77.format(split=split), f"banking77-{split}.csv")
    with path.open(encoding="utf-8", newline="") as file:
        return [(row["text"], row["category"]) for row in csv.DictReader(file)]


def _shuffled(examples: Iterable[Example]) -> list[Example]:
    """A fixed shuffle, so every optimizer and every seed sees the same split."""
    unique = list({example.input: example for example in examples}.values())
    random.Random(0).shuffle(unique)
    return unique


def _fetch(url: str, name: str) -> Path:
    path = DATA / name
    if not path.exists():
        DATA.mkdir(exist_ok=True)
        with urllib.request.urlopen(url) as response:
            path.write_bytes(response.read())
    return path
