from __future__ import annotations

import pytest

from gradchain import ParseError
from gradchain._parsing import as_number, as_text, ask_json, parse_object


@pytest.mark.parametrize(
    "text",
    [
        '{"a": 1}',
        'Here you go:\n```json\n{"a": 1}\n```',
        'Sure. {"a": 1} Hope that helps.',
        '[1, 2] then {"a": 1}',
        '{broken then {"a": 1}',
    ],
)
def test_parse_object_finds_the_first_object(text: str) -> None:
    assert parse_object(text) == {"a": 1}


def test_parse_object_keeps_nested_objects() -> None:
    assert parse_object('{"a": {"b": [1, {"c": 2}]}}') == {"a": {"b": [1, {"c": 2}]}}


@pytest.mark.parametrize("text", ["", "no json here", "[1, 2]", "{not: valid}"])
def test_parse_object_rejects_replies_without_an_object(text: str) -> None:
    with pytest.raises(ParseError):
        parse_object(text)


def test_ask_json_retries_with_the_error_and_then_succeeds() -> None:
    prompts: list[str] = []
    replies = iter(['{"x": ""}', '{"x": "ok"}'])

    def llm(system: str, prompt: str, /) -> str:
        prompts.append(prompt)
        return next(replies)

    assert ask_json(llm, "system", "question", ("x",)) == {"x": "ok"}
    assert prompts[0] == "question"
    assert prompts[1].startswith("question\n\nYour previous reply was unusable")
    assert "x" in prompts[1]


def test_ask_json_gives_up_after_the_last_attempt() -> None:
    calls: list[str] = []

    def llm(system: str, prompt: str, /) -> str:
        calls.append(prompt)
        return "nothing"

    with pytest.raises(ParseError):
        ask_json(llm, "system", "question", (), attempts=3)
    assert len(calls) == 3


def test_as_text_strips_and_serializes() -> None:
    data = {"s": "  hi ", "n": None, "l": [1, 2]}
    assert as_text(data, "s") == "hi"
    assert as_text(data, "n") == ""
    assert as_text(data, "missing") == ""
    assert as_text(data, "l") == "[1, 2]"


@pytest.mark.parametrize(
    ("value", "expected"),
    [(0.25, 0.25), (2, 2.0), ("-0.5", -0.5), ("high", 7.0), (True, 7.0), (None, 7.0)],
)
def test_as_number_coerces_or_falls_back(value: object, expected: float) -> None:
    assert as_number({"k": value}, "k", 7.0) == expected


@pytest.mark.parametrize("value", ["nan", "inf", float("-inf")])
def test_as_number_rejects_non_finite_values(value: object) -> None:
    assert as_number({"k": value}, "k", 0.0) == 0.0
