from __future__ import annotations

from types import SimpleNamespace
from typing import Any, cast

import anthropic
import pytest

from gradchain import AnthropicLLM, LLMError


class Recorder:
    def __init__(self, response: SimpleNamespace) -> None:
        self.response = response
        self.kwargs: dict[str, Any] | None = None

    def create(self, **kwargs: Any) -> SimpleNamespace:
        self.kwargs = kwargs
        return self.response


class FakeClient:
    def __init__(self, *blocks: tuple[str, str], stop_reason: str = "end_turn") -> None:
        response = SimpleNamespace(
            stop_reason=stop_reason,
            content=[SimpleNamespace(type=kind, text=text) for kind, text in blocks],
            usage=SimpleNamespace(input_tokens=10, output_tokens=3),
        )
        self.messages = Recorder(response)
        self.beta = SimpleNamespace(messages=Recorder(response))

    def build(self, **options: Any) -> AnthropicLLM:
        return AnthropicLLM(client=cast(anthropic.Anthropic, self), **options)


def test_default_model_uses_server_side_fallbacks() -> None:
    client = FakeClient(("thinking", ""), ("text", "Hello"), ("text", " there"))
    reply = client.build()("Be kind.", "Hi")

    assert reply == "Hello there"
    assert client.messages.kwargs is None
    assert client.beta.messages.kwargs == {
        "betas": ["server-side-fallback-2026-07-01"],
        "fallbacks": "default",
        "model": "claude-opus-5-5",
        "max_tokens": 16_000,
        "messages": [{"role": "user", "content": "Hi"}],
        "system": "Be kind.",
    }


def test_models_without_fallbacks_use_the_standard_endpoint() -> None:
    client = FakeClient(("text", "ok"))
    client.build(model="claude-haiku-5-5", effort="low", max_tokens=512)("s", "p")

    assert client.beta.messages.kwargs is None
    assert client.messages.kwargs == {
        "model": "claude-haiku-5-5",
        "max_tokens": 512,
        "messages": [{"role": "user", "content": "p"}],
        "system": "s",
        "output_config": {"effort": "low"},
    }


def test_an_empty_system_prompt_is_left_out() -> None:
    client = FakeClient(("text", "ok"))
    client.build(fallbacks=False)("", "p")

    assert client.messages.kwargs is not None
    assert "system" not in client.messages.kwargs


def test_token_usage_adds_up_across_calls() -> None:
    llm = FakeClient(("text", "ok")).build()
    llm("s", "p")
    llm("s", "p")

    assert (llm.input_tokens, llm.output_tokens) == (20, 6)


def test_builds_a_client_from_the_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    llm = AnthropicLLM()

    assert isinstance(llm._client, anthropic.Anthropic)
    assert llm.fallbacks


def test_fallbacks_can_be_turned_off() -> None:
    client = FakeClient(("text", "ok"))
    llm = client.build(fallbacks=False)
    llm("s", "p")

    assert client.beta.messages.kwargs is None
    assert client.messages.kwargs is not None
    assert repr(llm) == "AnthropicLLM(model='claude-opus-5-5', effort=None)"


@pytest.mark.parametrize(
    ("blocks", "stop_reason", "message"),
    [
        ((), "refusal", "declined"),
        ((("text", "partial"),), "max_tokens", "max_tokens"),
        ((("text", "  "),), "end_turn", "no text"),
    ],
)
def test_unusable_replies_raise(
    blocks: tuple[tuple[str, str], ...], stop_reason: str, message: str
) -> None:
    client = FakeClient(*blocks, stop_reason=stop_reason)

    with pytest.raises(LLMError, match=message):
        client.build()("s", "p")
