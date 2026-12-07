"""Gradient descent toward a numeric KPI through a chain of LLM agents."""

from gradchain._parsing import ParseError
from gradchain._state import Gradient, Step
from gradchain.agent import Agent, Pipeline, Trace, forward
from gradchain.llm import LLM, AnthropicLLM, LLMError
from gradchain.objective import Evaluation, Objective, Score, Scorer, per_example
from gradchain.optimizer import Optimizer, Result

__version__ = "0.4.1"

__all__ = [
    "LLM",
    "Agent",
    "AnthropicLLM",
    "Evaluation",
    "Gradient",
    "LLMError",
    "Objective",
    "Optimizer",
    "ParseError",
    "Pipeline",
    "Result",
    "Score",
    "Scorer",
    "Step",
    "Trace",
    "__version__",
    "forward",
    "per_example",
]
