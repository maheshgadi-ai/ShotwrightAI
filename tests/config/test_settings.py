"""Settings: defaults, environment overrides, and blank values from `.env.example`."""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from shotwright.config import Settings

ROOT = Path(__file__).resolve().parents[2]


def test_defaults() -> None:
    settings = Settings(_env_file=None)
    assert settings.shotwright_profile == "budget"
    assert settings.shotwright_output_dir == Path("outputs")
    assert settings.llm_timeout_seconds == 60.0  # shared agentkit field still present


def test_environment_overrides(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SHOTWRIGHT_PROFILE", "default")
    monkeypatch.setenv("SHOTWRIGHT_OUTPUT_DIR", "/tmp/catalog")
    settings = Settings(_env_file=None)
    assert settings.shotwright_profile == "default"
    assert settings.shotwright_output_dir == Path("/tmp/catalog")


def test_unknown_profile_is_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SHOTWRIGHT_PROFILE", "premium")
    with pytest.raises(ValidationError):
        Settings(_env_file=None)


def test_env_example_with_blank_values_falls_back_to_defaults() -> None:
    example = ROOT / ".env.example"
    settings = Settings(_env_file=example)
    assert settings.shotwright_profile == "budget"
    assert settings.openai_api_key is None
    assert settings.anthropic_api_key is None
    assert settings.llm_timeout_seconds == 60.0
    assert settings.langfuse_base_url == "https://cloud.langfuse.com"
    assert not settings.tracing_enabled


def test_env_example_values_are_blank() -> None:
    lines = (ROOT / ".env.example").read_text(encoding="utf-8").splitlines()
    assignments = [ln for ln in lines if ln.strip() and not ln.lstrip().startswith("#")]
    assert assignments, ".env.example lists no variables"
    assert all(ln.split("=", 1)[1].strip() == "" for ln in assignments)
