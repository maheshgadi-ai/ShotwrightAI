"""Roles, routing profiles, the generator's image model, and the cross-role rules.

The vision roles (`style_analyst`, `inspector`, `judge`) are chat roles routed by
mg-agentkit's `ModelRouter` from a profile YAML. The `generator` role is an image model,
chosen per profile in `generator.yaml` and served by the library's image client.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal, get_args

import yaml
from agentkit.config import (
    IMAGE_CONFIG_PATH,
    ConfigurationError,
    ModelSpec,
    load_image_config,
    load_models_config,
)
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from shotwright.config.settings import ProfileName, Settings

PROFILES_DIR = Path(__file__).parent / "profiles"
GENERATOR_PATH = PROFILES_DIR / "generator.yaml"

PROFILES: tuple[str, ...] = get_args(ProfileName)
DEFAULT_PROFILE: ProfileName = "budget"

GENERATOR_ROLE = "generator"
CHAT_ROLES = ("style_analyst", "inspector", "judge")
ROLES = ("style_analyst", GENERATOR_ROLE, "inspector", "judge")


class GeneratorSpec(BaseModel):
    """The image model that serves the generator role in one profile."""

    model_config = ConfigDict(extra="forbid")

    provider: Literal["openai"]
    model: str = Field(min_length=1)
    quality: Literal["low", "medium", "high"]
    timeout_seconds: float = Field(default=180.0, gt=0)  # per image request

    @property
    def label(self) -> str:
        """Return `provider:model`."""
        return f"{self.provider}:{self.model}"


def profile_path(profile: str) -> Path:
    """Return the routing profile file for a profile name.

    Raises:
        ConfigurationError: If the profile name is unknown.
    """
    if profile not in PROFILES:
        raise ConfigurationError(f"Unknown profile {profile!r}; choose one of {list(PROFILES)}")
    return PROFILES_DIR / f"{profile}.yaml"


def load_generator_spec(
    profile: str, settings: Settings | None = None, *, path: Path = GENERATOR_PATH
) -> GeneratorSpec:
    """Return the generator's image model for `profile`, after the `IMAGE_MODEL` override.

    Raises:
        ConfigurationError: If the file is invalid, the profile is missing, or the
            model is unknown to (or deprecated in) the library's image model file.
    """
    profile_path(profile)
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        spec = GeneratorSpec.model_validate(data["profiles"][profile])
    except FileNotFoundError as exc:
        raise ConfigurationError(f"Generator config not found: {exc.filename}") from exc
    except (KeyError, TypeError, yaml.YAMLError, ValidationError) as exc:
        raise ConfigurationError(f"Invalid generator config {path} [{profile}]: {exc}") from exc
    if settings is not None and settings.image_model:
        spec = spec.model_copy(update={"model": settings.image_model})
    load_image_config(spec.model, path=IMAGE_CONFIG_PATH)  # refuses unknown or deprecated
    return spec


def role_rule_problems(chat: dict[str, ModelSpec], generator: GeneratorSpec) -> list[str]:
    """Return every broken cross-role rule (empty when the routing is acceptable).

    - The inspector must use a different provider than the generator, so an image is
      never judged by the same vendor's models that made it.
    - The judge must use a different model from the inspector.
    """
    problems: list[str] = []
    inspector, judge = chat["inspector"], chat["judge"]
    if inspector.provider == generator.provider:
        problems.append(
            f"inspector ({inspector.label}) must use a different provider than the "
            f"generator ({generator.label})"
        )
    if judge.model == inspector.model:
        problems.append(f"judge and inspector must use different models (both {judge.model})")
    return problems


def resolve_roles(profile: str, settings: Settings) -> tuple[dict[str, ModelSpec], GeneratorSpec]:
    """Resolve every role for `profile` (env overrides applied) and enforce the rules.

    `MODELS_CONFIG_PATH`, when set, replaces the profile's routing file, as in the library.

    Raises:
        ConfigurationError: If a profile is invalid or a cross-role rule is broken.
    """
    path = settings.models_config_path or profile_path(profile)
    models = load_models_config(path, roles=CHAT_ROLES)
    chat = {role: models.resolve(role, settings) for role in CHAT_ROLES}
    generator = load_generator_spec(profile, settings)
    problems = role_rule_problems(chat, generator)
    if problems:
        raise ConfigurationError(f"Profile {profile!r}: " + "; ".join(problems))
    return chat, generator
