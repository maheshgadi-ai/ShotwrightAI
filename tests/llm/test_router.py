"""The router for vision roles: profile selection, tracing tag, rules, budget cap."""

from __future__ import annotations

import pytest
from agentkit.config import ConfigurationError
from agentkit.observability import Tracer
from agentkit.testing import FakeLangfuse

from shotwright.config import Settings
from shotwright.llm import build_router


def test_budget_profile_is_the_default() -> None:
    router = build_router(Settings(_env_file=None))
    assert router.resolve("inspector").model == "claude-sonnet-5-5"


def test_profile_argument_wins_over_setting() -> None:
    router = build_router(Settings(_env_file=None), profile="default")
    assert router.resolve("inspector").model == "claude-opus-5-5"


def test_generator_is_not_a_chat_role() -> None:
    router = build_router(Settings(_env_file=None))
    with pytest.raises(ConfigurationError, match="Unknown role"):
        router.resolve("generator")


def test_traces_are_tagged_for_the_app() -> None:
    router = build_router(Settings(_env_file=None))
    assert router.tracer.trace_attributes["tags"] == ["app:shotwright"]


def test_explicit_tracer_and_budget_cap_are_used() -> None:
    tracer = Tracer(FakeLangfuse(), app_name="shotwright")
    router = build_router(Settings(_env_file=None), tracer=tracer, max_cost_usd=1.5)
    assert router.tracer is tracer
    assert router.budget is not None
    assert router.budget.remaining_usd == pytest.approx(1.5)


def test_rules_are_checked_before_building(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MODEL__INSPECTOR", "openai:gpt-6.1-terra")
    with pytest.raises(ConfigurationError, match="different provider"):
        build_router(Settings(_env_file=None))
