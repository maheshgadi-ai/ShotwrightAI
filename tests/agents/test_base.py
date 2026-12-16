"""The shared agent base reads prompts from the `shotwright.prompts` package."""

from __future__ import annotations

from typing import ClassVar

import pytest
from pydantic import BaseModel

from shotwright.agents.base import ShotwrightAgent
from shotwright.config import Settings
from shotwright.llm import build_router


class _In(BaseModel):
    text: str


class _Out(BaseModel):
    verdict: str


class _Probe(ShotwrightAgent[_In, _Out]):
    name: ClassVar[str] = "probe"
    role: ClassVar[str] = "inspector"
    prompt_file: ClassVar[str] = "does_not_exist"
    input_schema: ClassVar[type[BaseModel]] = _In
    output_schema: ClassVar[type[BaseModel]] = _Out


def test_agents_load_prompts_from_the_app_package() -> None:
    agent = _Probe(build_router(Settings(_env_file=None)))
    assert agent.prompts_package == "shotwright.prompts"
    with pytest.raises((FileNotFoundError, ValueError)):
        _ = agent.system_prompt
