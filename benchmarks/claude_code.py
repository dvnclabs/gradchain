"""A model backend for machines that have a Claude Code login and no API key.

It calls ``claude -p``, Claude Code's headless mode. Claude Code adds context of its own
to every prompt (details of the environment and the user's CLAUDE.md), so runs through
this backend are less clean than runs through the API. Use it to try the benchmark out,
and the API for numbers you publish.
"""

from __future__ import annotations

import json
import subprocess
import tempfile
import threading
import time
from typing import Any

from gradchain import LLMError

ATTEMPTS = 4
BACKOFF = 15.0  # seconds before the second attempt; doubles after each failure
DECLINED = ("safeguards flagged", "can't help with this")  # how Claude Code reports a refusal


class ClaudeCodeLLM:
    """Claude through the Claude Code command line.

    Args:
        model: Claude model ID.
        fallback: Model that answers a request ``model`` declines, the way the API's
            fallbacks do. Without one, a declined request raises ``LLMError``.
        timeout: Seconds to wait for one reply.

    Attributes:
        input_tokens: Input tokens used so far, including the context Claude Code adds.
        output_tokens: Output tokens used so far.
    """

    def __init__(self, model: str, *, fallback: str | None = None, timeout: float = 900) -> None:
        self.model = model
        self.fallback = fallback
        self.timeout = timeout
        self.input_tokens = 0
        self.output_tokens = 0
        self._lock = threading.Lock()
        # An empty directory keeps project files and project instructions out of the prompt.
        self._cwd = tempfile.mkdtemp(prefix="gradchain-benchmark-")

    def __call__(self, system: str, prompt: str, /) -> str:
        try:
            reply = self._ask(self.model, system, prompt)
        except LLMError:
            if self.fallback is None:
                raise
            reply = self._ask(self.fallback, system, prompt)
        usage = reply["usage"]
        with self._lock:
            self.input_tokens += (
                usage["input_tokens"]
                + usage["cache_creation_input_tokens"]
                + usage["cache_read_input_tokens"]
            )
            self.output_tokens += usage["output_tokens"]
        return str(reply["result"])

    def _ask(self, model: str, system: str, prompt: str) -> dict[str, Any]:
        """One reply from ``claude -p``, retried when the command itself fails."""
        command = ["claude", "-p", "--model", model, "--output-format", "json"]
        command += ["--tools", "", "--strict-mcp-config", "--no-session-persistence"]
        # Without a system prompt of its own, Claude Code would use its coding-agent prompt.
        command += ["--system-prompt", system or "You are a helpful assistant."]
        problem = ""
        for attempt in range(ATTEMPTS):
            if attempt:
                time.sleep(BACKOFF * 2 ** (attempt - 1))
            done = subprocess.run(
                command,
                input=prompt,
                capture_output=True,
                text=True,
                cwd=self._cwd,
                timeout=self.timeout,
                check=False,
            )
            try:
                reply: dict[str, Any] = json.loads(done.stdout)
                if not reply["is_error"]:
                    return reply
                problem = str(reply["result"])
            except (ValueError, KeyError):
                problem = done.stderr or done.stdout
            if any(marker in problem for marker in DECLINED):
                raise LLMError(f"{model} declined the request")
        raise RuntimeError(f"claude -p failed: {problem[:500]}")
