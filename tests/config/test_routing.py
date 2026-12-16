"""Profiles, the generator's image model, and the provider and model rules between roles."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml
from agentkit.config import (
    ConfigurationError,
    ModelSpec,
    deprecated_references,
    load_deprecations,
    load_models_config,
)

from shotwright.config import (
    CHAT_ROLES,
    DEFAULT_PROFILE,
    GENERATOR_PATH,
    PROFILES,
    ROLES,
    GeneratorSpec,
    Settings,
    load_generator_spec,
    profile_path,
    resolve_roles,
    role_rule_problems,
)


def test_roles_and_profiles() -> None:
    assert set(ROLES) == {"style_analyst", "generator", "inspector", "judge"}
    assert set(CHAT_ROLES) == set(ROLES) - {"generator"}
    assert set(PROFILES) == {"default", "budget"}
    assert DEFAULT_PROFILE == "budget"
    assert Settings().shotwright_profile == "budget"


@pytest.mark.parametrize("profile", PROFILES)
def test_profile_loads_and_names_only_declared_roles(profile: str) -> None:
    config = load_models_config(profile_path(profile), roles=CHAT_ROLES)
    assert set(config.roles) == set(CHAT_ROLES)  # every role routed explicitly


@pytest.mark.parametrize("profile", PROFILES)
def test_profiles_use_no_deprecated_model(profile: str) -> None:
    assert deprecated_references(profile_path(profile)) == {}


def test_generator_file_names_every_profile_and_no_deprecated_model() -> None:
    # The library's deprecated_references() doesn't read this file's shape, so check directly.
    entries = yaml.safe_load(GENERATOR_PATH.read_text(encoding="utf-8"))["profiles"]
    assert set(entries) == set(PROFILES)
    deprecated = load_deprecations()
    assert {e["model"] for e in entries.values()} & set(deprecated) == set()


@pytest.mark.parametrize("profile", PROFILES)
def test_profile_obeys_role_rules(profile: str) -> None:
    chat, generator = resolve_roles(profile, Settings())
    assert chat["inspector"].provider != generator.provider
    assert chat["judge"].model != chat["inspector"].model
    assert role_rule_problems(chat, generator) == []


@pytest.mark.parametrize("profile", PROFILES)
def test_generator_model_is_a_current_image_model(profile: str) -> None:
    spec = load_generator_spec(profile)
    assert spec.provider == "openai"
    assert spec.model.startswith("gpt-image-")


def test_default_profile_is_not_weaker_than_budget() -> None:
    budget, _ = resolve_roles("budget", Settings())
    default, _ = resolve_roles("default", Settings())
    assert budget["inspector"].model != default["inspector"].model
    assert load_generator_spec("default").quality == "high"


def test_inspector_on_generator_provider_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MODEL__INSPECTOR", "openai:gpt-6.2-sol")
    with pytest.raises(ConfigurationError, match="different provider than the generator"):
        resolve_roles("budget", Settings())


def test_judge_on_inspector_model_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MODEL__JUDGE", "anthropic:claude-sonnet-5-5")
    with pytest.raises(ConfigurationError, match="judge and inspector"):
        resolve_roles("budget", Settings())


def test_rule_check_reports_every_problem() -> None:
    same = ModelSpec(provider="openai", model="gpt-6.2-sol")
    generator = GeneratorSpec(provider="openai", model="gpt-image-2.6-flare", quality="medium")
    problems = role_rule_problems({"inspector": same, "judge": same}, generator)
    assert len(problems) == 2


def test_image_model_override(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("IMAGE_MODEL", "gpt-image-2.5-sunburst")
    assert load_generator_spec("budget", Settings()).model == "gpt-image-2.5-sunburst"


@pytest.mark.parametrize("model", ["gpt-image-2", "dall-e-3", "not-a-model"])
def test_deprecated_or_unknown_image_model_is_refused(
    monkeypatch: pytest.MonkeyPatch, model: str
) -> None:
    monkeypatch.setenv("IMAGE_MODEL", model)
    with pytest.raises(ConfigurationError):
        load_generator_spec("budget", Settings())


def test_unknown_profile_is_refused() -> None:
    with pytest.raises(ConfigurationError, match="Unknown profile"):
        profile_path("premium")


def test_generator_file_rejects_unknown_keys(tmp_path: Path) -> None:
    path = tmp_path / "generator.yaml"
    path.write_text(
        "profiles:\n  budget: {provider: openai, model: gpt-image-2.6-flare, quality: medium,"
        " qualty: high}\n",
        encoding="utf-8",
    )
    with pytest.raises(ConfigurationError, match="Invalid generator config"):
        load_generator_spec("budget", path=path)


def test_undeclared_role_in_a_profile_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "models.yaml"
    path.write_text(
        "default: {provider: anthropic, model: claude-haiku-5-5}\n"
        "roles:\n  inspecter: {provider: anthropic, model: claude-haiku-5-5}\n",
        encoding="utf-8",
    )
    with pytest.raises(ConfigurationError, match="undeclared role"):
        load_models_config(path, roles=CHAT_ROLES)


def test_budget_inspector_is_not_downgraded() -> None:
    config = load_models_config(profile_path("budget"), roles=CHAT_ROLES)
    assert config.default.model == "claude-haiku-5-5"  # the budget fallback stays cheap
    chat, _ = resolve_roles("budget", Settings())
    assert chat["inspector"].label == "anthropic:claude-sonnet-5-5"
    assert chat["inspector"].reasoning_effort == "medium"
    assert chat["judge"].model != chat["inspector"].model
