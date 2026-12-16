"""The shared base for ShotwrightAI agents: prompts come from `shotwright.prompts`, and
model calls report their own cost."""

from __future__ import annotations

from typing import ClassVar, TypeVar

from agentkit.agents import BaseAgent
from agentkit.llm import StructuredResult
from pydantic import BaseModel

from shotwright.schemas import CallCost

InputT = TypeVar("InputT", bound=BaseModel)
OutputT = TypeVar("OutputT", bound=BaseModel)


class ShotwrightAgent(BaseAgent[InputT, OutputT]):
    """An agent whose prompt file lives in the `shotwright.prompts` package."""

    prompts_package: ClassVar[str | None] = "shotwright.prompts"


def call_cost(result: StructuredResult) -> CallCost:
    """One call's cost and tokens, from its own result (safe under concurrent calls)."""
    return CallCost(
        cost_usd=result.cost_usd,
        input_tokens=result.usage.input_tokens,
        output_tokens=result.usage.output_tokens,
        model=result.model,
    )
