"""The language model interface and an adapter for Claude."""

from __future__ import annotations

import threading
from typing import TYPE_CHECKING, Any, Literal, Protocol

if TYPE_CHECKING:
    import anthropic

Effort = Literal["low", "medium", "high", "xhigh", "max"]

DEFAULT_MODEL = "claude-opus-5-5"

# Models that accept server-side refusal fallbacks in their "default" form.
_FALLBACK_MODELS = frozenset(
    {
        "claude-fable-5-1",
        "claude-mythos-5-1",
        "claude-opus-5-5",
        "claude-opus-5",
        "claude-sonnet-5-5",
    }
)
_FALLBACK_BETA = "server-side-fallback-2026-07-01"


class LLM(Protocol):
    """Anything that turns a system prompt and a user prompt into a text reply.

    A plain function with the signature ``(system, prompt) -> str`` qualifies, so any
    provider can be plugged in with a few lines of code. The optimizer calls it from
    several threads at once; set ``Optimizer.max_workers=1`` if it is not thread-safe.
    """

    def __call__(self, system: str, prompt: str, /) -> str: ...


class LLMError(RuntimeError):
    """The model returned no usable text."""


class AnthropicLLM:
    """Claude through the official ``anthropic`` SDK.

    Args:
        model: Claude model ID.
        max_tokens: Output cap per call. A reply that hits it raises ``LLMError``,
            because truncated output cannot be parsed reliably.
        effort: Optional ``output_config.effort`` level.
        fallbacks: Retry declined requests on Anthropic's recommended fallback model.
            ``None`` enables it for models that support it. Set ``False`` for clients
            on Amazon Bedrock, Vertex AI or Microsoft Foundry, which lack the feature.
        client: A preconfigured ``anthropic.Anthropic`` client. By default one is
            created from the environment (``ANTHROPIC_API_KEY`` or an ``ant`` profile).

    Attributes:
        input_tokens: Input tokens billed so far, across every call.
        output_tokens: Output tokens billed so far. Multiply both by your model's prices
            to see what a run cost.
    """

    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        *,
        max_tokens: int = 16_000,
        effort: Effort | None = None,
        fallbacks: bool | None = None,
        client: anthropic.Anthropic | None = None,
    ) -> None:
        if client is None:
            try:
                import anthropic
            except ImportError as exc:  # pragma: no cover - depends on the environment
                raise ImportError(
                    "AnthropicLLM needs the anthropic package: pip install 'gradchain[anthropic]'"
                ) from exc
            client = anthropic.Anthropic()
        self.model = model
        self.max_tokens = max_tokens
        self.effort = effort
        self.fallbacks = model in _FALLBACK_MODELS if fallbacks is None else fallbacks
        self.input_tokens = 0
        self.output_tokens = 0
        self._client = client
        self._lock = threading.Lock()

    def __repr__(self) -> str:
        return f"AnthropicLLM(model={self.model!r}, effort={self.effort!r})"

    def __call__(self, system: str, prompt: str, /) -> str:
        params: dict[str, Any] = {
            "model": self.model,
            "max_tokens": self.max_tokens,
            "messages": [{"role": "user", "content": prompt}],
        }
        if system:
            params["system"] = system
        if self.effort is not None:
            params["output_config"] = {"effort": self.effort}

        response: Any
        if self.fallbacks:
            response = self._client.beta.messages.create(
                betas=[_FALLBACK_BETA], fallbacks="default", **params
            )
        else:
            response = self._client.messages.create(**params)
        with self._lock:
            self.input_tokens += response.usage.input_tokens
            self.output_tokens += response.usage.output_tokens

        if response.stop_reason == "refusal":
            raise LLMError(f"{self.model} declined the request")
        if response.stop_reason == "max_tokens":
            raise LLMError(f"{self.model} reached max_tokens={self.max_tokens}")
        text = "".join(block.text for block in response.content if block.type == "text")
        if not text.strip():
            raise LLMError(f"{self.model} returned no text")
        return text
