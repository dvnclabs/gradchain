from __future__ import annotations

import ast
import json
import sys
from collections.abc import Sequence
from pathlib import Path

import pytest
from fakes import FakeLLM, chain, solo

from gradchain import Evaluation, Optimizer, Score, Trace, per_example
from gradchain._state import State


def test_max_cost_tracks_objective_cost_and_stops_cleanly(tmp_path: Path) -> None:
    def costed_objective(traces: Sequence[Trace]) -> Evaluation:
        scores = tuple(float(trace.output.count("+")) for trace in traces)
        return Evaluation(sum(scores) / len(scores), "costed", scores, cost=155.0)

    llm = FakeLLM()
    ckpt = tmp_path / "cost.json"
    optimizer = Optimizer(costed_objective, llm, target=10.0)
    result = optimizer.optimize(solo(), ["t1"], steps=10, max_cost=400.0, checkpoint=ckpt)

    # Initial (155) + step 0 (155 -> 310) + step 1 (155 -> 465 >= 400 -> stop before step 2)
    assert len(result.steps) == 2
    assert result.cost == pytest.approx(465.0)
    assert all(step.cost == pytest.approx(155.0) for step in result.steps)

    # Resuming with the same max_cost does no more steps; raising max_cost continues cleanly.
    same = optimizer.optimize(solo(), ["t1"], steps=10, max_cost=400.0, checkpoint=ckpt)
    assert len(same.steps) == 2
    assert same.cost == pytest.approx(465.0)

    continued = optimizer.optimize(solo(), ["t1"], steps=10, max_cost=600.0, checkpoint=ckpt)
    assert len(continued.steps) == 3
    assert continued.cost == pytest.approx(620.0)


def test_per_example_sums_costs_and_propagates_refused() -> None:
    def scorer(task: str, output: str) -> Score:
        if task == "bad":
            return Score(10.0, "invalid_input", cost=0.0, refused=True)
        return Score(1.0, "ok", cost=155.0, refused=False)

    objective = per_example(scorer)
    ev = objective([Trace("ok", ("x",)), Trace("bad", ("y",))])

    assert ev.cost == pytest.approx(155.0)
    assert ev.refused is True
    assert ev.scores == (1.0, 10.0)


def test_pre_spend_refusal_triggers_zero_cost_repair_without_lr_decay() -> None:
    # First edit produces an invalid spec ("BAD"); repair turns it into a valid gain ("++").
    edits = iter(["BAD", "++"])

    def objective(traces: Sequence[Trace]) -> Evaluation:
        out = traces[0].output
        if "BAD" in out:
            return Evaluation(
                0.0, "validator refused: invalid_input", (0.0,), cost=0.0, refused=True
            )
        val = float(out.count("+"))
        return Evaluation(val, f"measured {val}", (val,), cost=155.0, refused=False)

    llm = FakeLLM(edit=lambda _instructions: next(edits))
    optimizer = Optimizer(objective, llm, target=2.0, lr=0.4, max_repairs=2)
    result = optimizer.optimize(solo(), ["t1"], steps=3)

    assert result.reached_target
    assert len(result.steps) == 1
    step = result.steps[0]
    assert step.accepted is True
    assert step.refused is False
    assert step.repairs == 1
    assert step.lr == pytest.approx(0.4)
    assert step.cost == pytest.approx(155.0)
    # Repair prompt carried the exact refusal diagnostic
    assert any("invalid_input" in p for p in llm.prompts("step"))


def test_repeated_pre_spend_refusal_stops_after_max_repairs() -> None:
    def objective(traces: Sequence[Trace]) -> Evaluation:
        out = traces[0].output
        if "BAD" in out:
            return Evaluation(0.0, "refused: spin rule", (0.0,), cost=0.0, refused=True)
        return Evaluation(1.0, "ok", (1.0,), cost=100.0)

    llm = FakeLLM(edit=lambda _instructions: "BAD")
    optimizer = Optimizer(objective, llm, target=5.0, lr=0.4, min_lr=0.4, max_repairs=2)
    result = optimizer.optimize(solo(), ["t1"], steps=5)

    assert len(result.steps) == 1
    assert result.steps[0].refused is True
    assert result.steps[0].accepted is False
    assert result.steps[0].repairs == 2
    assert result.steps[0].cost == pytest.approx(0.0)
    assert result.cost == pytest.approx(100.0)


def test_max_examples_selects_worst_scoring_inputs() -> None:
    scores_by_task = {"t0": 0.9, "t1": 0.1, "t2": 0.8, "t3": 0.2, "t4": 0.7}

    def objective(traces: Sequence[Trace]) -> Evaluation:
        vals = tuple(scores_by_task[t.input] + t.output.count("+") for t in traces)
        return Evaluation(sum(vals) / len(vals), "summary", vals)

    llm = FakeLLM()
    optimizer = Optimizer(objective, llm, target=10.0, max_examples=2, maximize=True)
    optimizer.optimize(solo(), list(scores_by_task), steps=1)

    backward = llm.prompts("backward")[0]
    assert '<examples shown="2" total="5">' in backward
    assert '<example index="1">' in backward  # score 0.1 (worst)
    assert '<example index="3">' in backward  # score 0.2 (second worst)
    assert '<example index="0">' not in backward


def test_length_penalty_rejects_bloated_instructions() -> None:
    def objective(traces: Sequence[Trace]) -> Evaluation:
        val = float(traces[0].output.count("+"))
        return Evaluation(val, "ok", (val,))

    # Gains +1 KPI but adds 1000 junk characters -> rejected when length_penalty=0.01 (penalty 10.0)
    llm = FakeLLM(edit=lambda instructions: instructions + "+" + "x" * 1000)
    optimizer = Optimizer(objective, llm, target=5.0, lr=0.4, min_lr=0.4, length_penalty=0.01)
    result = optimizer.optimize(solo(), ["t1"], steps=3)

    assert not any(step.accepted for step in result.steps)
    assert result.kpi == 0.0


def test_v03_checkpoint_loads_backwards_compatibly(tmp_path: Path) -> None:
    ckpt = tmp_path / "v03.json"
    v03_payload = {
        "version": 1,
        "pool": [
            {
                "agents": [{"name": "a", "role": "First.", "instructions": ""}],
                "traces": [{"input": "t1", "outputs": [""]}],
                "evaluation": {"kpi": 1.0, "feedback": "init", "scores": [1.0]},
                "samples": [1.0],
                "origin": None,
                "gradients": [],
                "proposals": 0,
            }
        ],
        "steps": [
            {
                "index": 0,
                "parent": None,
                "agents": [{"name": "a", "role": "First.", "instructions": "+"}],
                "updated": ["a"],
                "summaries": ["added +"],
                "lr": 0.3,
                "expected_delta": 1.0,
                "kpi_before": 1.0,
                "kpi_after": 2.0,
                "p_value": None,
                "accepted": True,
            }
        ],
        "pending": None,
        "calls": 4,
    }
    ckpt.write_text(json.dumps(v03_payload), encoding="utf-8")
    loaded = State.load(ckpt)
    assert loaded.cost == 0.0
    assert loaded.steps[0].cost == 0.0
    assert loaded.steps[0].refused is False
    assert loaded.steps[0].repairs == 0


def test_v04_parameter_validation() -> None:
    llm = FakeLLM()
    obj = per_example(lambda _t, _o: 1.0)
    with pytest.raises(ValueError, match="max_examples"):
        Optimizer(obj, llm, max_examples=0)
    with pytest.raises(ValueError, match="length_penalty"):
        Optimizer(obj, llm, length_penalty=-0.1)
    with pytest.raises(ValueError, match="max_repairs"):
        Optimizer(obj, llm, max_repairs=-1)
    with pytest.raises(ValueError, match="max_cost"):
        Optimizer(obj, llm).optimize(chain(), ["t"], max_cost=-5.0)


def test_evaluate_repeat_index_sets_and_resets_slot_even_on_error() -> None:
    class SeededObjective:
        def __init__(self, *, fail_on_slot: int | None = None) -> None:
            self.active_slot = 0
            self.seen_slots: list[int] = []
            self.fail_on_slot = fail_on_slot

        def _set_measurement_slot(self, slot: int) -> None:
            self.active_slot = slot

        def __call__(self, traces: Sequence[Trace]) -> Evaluation:
            _ = traces
            slot = self.active_slot
            self.seen_slots.append(slot)
            if self.fail_on_slot is not None and slot == self.fail_on_slot:
                raise RuntimeError(f"boom on slot {slot}")
            val = float(slot + 1)
            return Evaluation(val, f"slot={slot}", (val,), cost=10.0)

    llm = FakeLLM()
    obj = SeededObjective()
    opt = Optimizer(obj, llm)
    agents = solo()

    with pytest.raises(ValueError, match="non-negative"):
        opt.evaluate(agents, ["t1"], repeat_index=-1)

    ev0 = obj([Trace("t1", ("x",))])
    ev2 = opt.evaluate(agents, ["t1"], repeat_index=2)
    ev_after = obj([Trace("t1", ("x",))])

    assert ev0.kpi == pytest.approx(1.0)
    assert ev2.kpi == pytest.approx(3.0)
    assert ev_after.kpi == pytest.approx(1.0)
    assert obj.active_slot == 0
    assert obj.seen_slots == [0, 2, 0]

    failing = SeededObjective(fail_on_slot=2)
    opt_fail = Optimizer(failing, llm)
    with pytest.raises(RuntimeError, match="boom on slot 2"):
        opt_fail.evaluate(agents, ["t1"], repeat_index=2)
    assert failing.active_slot == 0

    # Slot-only objective (no _end_measurement) also resets slot to 0 after optimize(repeats=2).
    slot_only = SeededObjective()
    Optimizer(slot_only, llm, repeats=2, alpha=0.5).optimize(agents, ["t1"], steps=0)
    assert slot_only.active_slot == 0
    assert slot_only([Trace("t1", ("x",))]).kpi == pytest.approx(1.0)
    assert slot_only.seen_slots == [0, 1, 0]

    slot_only_fail = SeededObjective(fail_on_slot=1)
    with pytest.raises(RuntimeError, match="boom on slot 1"):
        Optimizer(slot_only_fail, llm, repeats=2, alpha=0.5).optimize(agents, ["t1"], steps=0)
    assert slot_only_fail.active_slot == 0


def test_checkpoint_and_measurement_lifecycle_hooks(tmp_path: Path) -> None:
    class HookedObjective:
        def __init__(self, *, bind_result: bool = True, fail_slot: int | None = None) -> None:
            self.bind_result = bind_result
            self.fail_slot = fail_slot
            self.events: list[tuple[str, object]] = []
            self.active_slot = 0

        def _bind_checkpoint(self, path: Path) -> bool:
            self.events.append(("bind", path))
            return self.bind_result

        def _unbind_checkpoint(self) -> None:
            self.events.append(("unbind", None))

        def _begin_measurement(self, repeats: int) -> None:
            self.events.append(("begin", repeats))
            self.active_slot = 0

        def _set_measurement_slot(self, slot: int) -> None:
            self.events.append(("slot", slot))
            self.active_slot = slot

        def _end_measurement(self, completed: bool) -> None:
            self.events.append(("end", completed))
            self.active_slot = 0

        def __call__(self, traces: Sequence[Trace]) -> Evaluation:
            _ = traces
            if self.fail_slot is not None and self.active_slot == self.fail_slot:
                raise RuntimeError("measurement failed")
            val = float(self.active_slot + 1)
            return Evaluation(val, "ok", (val,), cost=5.0)

    ckpt = tmp_path / "hooked.json"
    obj_bound = HookedObjective(bind_result=True)
    opt = Optimizer(obj_bound, FakeLLM(), repeats=2, alpha=0.5)
    res = opt.optimize(solo(), ["t1"], steps=0, checkpoint=ckpt)

    assert res.repeats == 2
    assert res.screened is False
    assert res.resumed is False
    assert res.resumed_from_step == 0
    assert res.cost == pytest.approx(10.0)
    assert obj_bound.events == [
        ("bind", ckpt),
        ("begin", 2),
        ("slot", 0),
        ("slot", 1),
        ("end", True),
        ("slot", 0),
        ("unbind", None),
    ]

    # Resume reports resumed=True; returning False from _bind_checkpoint skips _unbind_checkpoint.
    obj_external = HookedObjective(bind_result=False)
    res2 = Optimizer(obj_external, FakeLLM(), repeats=2, alpha=0.5).optimize(
        solo(), ["t1"], steps=0, checkpoint=ckpt
    )
    assert res2.resumed is True
    assert res2.resumed_from_step == 0
    assert obj_external.events == [("bind", ckpt)]

    # Failing mid-measurement invokes _end_measurement(False) and still unbinds checkpoint.
    ckpt_fail = tmp_path / "hooked-fail.json"
    obj_fail = HookedObjective(bind_result=True, fail_slot=1)
    with pytest.raises(RuntimeError, match="measurement failed"):
        Optimizer(obj_fail, FakeLLM(), repeats=2, alpha=0.5).optimize(
            solo(), ["t1"], steps=0, checkpoint=ckpt_fail
        )
    assert obj_fail.events == [
        ("bind", ckpt_fail),
        ("begin", 2),
        ("slot", 0),
        ("slot", 1),
        ("end", False),
        ("slot", 0),
        ("unbind", None),
    ]


def test_core_package_self_containment_and_dependency_allowlist() -> None:
    """Core package ships only the 9 core modules with stdlib/core/anthropic-only imports."""
    import gradchain

    expected_modules = {
        "__init__.py",
        "_parsing.py",
        "_search.py",
        "_state.py",
        "agent.py",
        "llm.py",
        "objective.py",
        "optimizer.py",
        "prompts.py",
    }
    expected_core_stems = {name[:-3] for name in expected_modules if name != "__init__.py"}
    blocked_dynamic_loaders = {"importlib", "pkgutil", "runpy", "__import__", "import_module"}
    allowed_stdlib = sys.stdlib_module_names - blocked_dynamic_loaders

    pkg_dir = Path(gradchain.__file__).resolve().parent
    actual_modules = {path.relative_to(pkg_dir).as_posix() for path in pkg_dir.rglob("*.py")}
    assert actual_modules == expected_modules

    for rel_name in sorted(actual_modules):
        path = pkg_dir / rel_name
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".", 1)[0]
                    assert top not in blocked_dynamic_loaders, f"dynamic loader in {rel_name}"
                    if top == "gradchain":
                        parts = alias.name.split(".")
                        if len(parts) > 1:
                            assert parts[1] in expected_core_stems, (
                                f"unexpected core import {alias.name} in {rel_name}"
                            )
                    elif top == "anthropic":
                        assert rel_name == "llm.py", f"anthropic import outside llm.py: {rel_name}"
                    else:
                        assert top in allowed_stdlib, (
                            f"non-stdlib import {alias.name} in {rel_name}"
                        )
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                if node.level > 0:
                    assert node.level == 1, f"unexpected relative import depth in {rel_name}"
                    if mod:
                        assert mod.split(".", 1)[0] in expected_core_stems, (
                            f"unexpected relative import {mod} in {rel_name}"
                        )
                    else:
                        for alias in node.names:
                            assert alias.name in expected_core_stems, (
                                f"unexpected relative import .{alias.name} in {rel_name}"
                            )
                else:
                    top = mod.split(".", 1)[0]
                    assert top not in blocked_dynamic_loaders, f"dynamic loader in {rel_name}"
                    if top == "gradchain":
                        parts = mod.split(".")
                        if len(parts) > 1:
                            assert parts[1] in expected_core_stems, (
                                f"unexpected core import {mod} in {rel_name}"
                            )
                    elif top == "anthropic":
                        assert rel_name == "llm.py", f"anthropic import outside llm.py: {rel_name}"
                    else:
                        assert top in allowed_stdlib, f"non-stdlib import {mod} in {rel_name}"
            elif isinstance(node, ast.Name):
                assert node.id not in blocked_dynamic_loaders, (
                    f"dynamic loader reference {node.id} in {rel_name}"
                )
            elif isinstance(node, ast.Attribute):
                assert node.attr not in blocked_dynamic_loaders, (
                    f"dynamic loader attribute {node.attr} in {rel_name}"
                )

    pyproject = Path(__file__).resolve().parents[1] / "pyproject.toml"
    section = ""
    dependencies_val: object = None
    optional_extras: set[str] = set()
    for raw_line in pyproject.read_text(encoding="utf-8").splitlines():
        line = raw_line.split("#", 1)[0].strip()
        if not line:
            continue
        if line.startswith("[") and line.endswith("]"):
            section = line[1:-1].strip()
            continue
        if "=" in line:
            key, val = (part.strip() for part in line.split("=", 1))
            if section == "project" and key == "dependencies":
                dependencies_val = ast.literal_eval(val)
            elif section == "project.optional-dependencies":
                optional_extras.add(key)

    assert dependencies_val == []
    assert optional_extras == {"anthropic"}
