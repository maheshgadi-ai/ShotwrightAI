"""Build mg-agentkit's role router for a ShotwrightAI profile, with the routing rules checked."""

from __future__ import annotations

from agentkit.llm import ModelRouter
from agentkit.observability import Tracer

from shotwright.config import CHAT_ROLES, Settings, profile_path, resolve_roles
from shotwright.observability import build_app_tracer


def build_router(
    settings: Settings,
    *,
    profile: str | None = None,
    tracer: Tracer | None = None,
    max_cost_usd: float | None = None,
) -> ModelRouter:
    """Return a router for the vision roles of `profile` (else `SHOTWRIGHT_PROFILE`).

    The cross-role rules (inspector on a different provider than the generator, judge on a
    different model from the inspector) are checked first, after environment overrides.

    Raises:
        ConfigurationError: If the profile is invalid or breaks a routing rule.
    """
    name = profile or settings.shotwright_profile
    resolve_roles(name, settings)
    return ModelRouter.from_settings(
        settings,
        default_profile=profile_path(name),
        roles=CHAT_ROLES,
        tracer=tracer or build_app_tracer(settings),
        max_cost_usd=max_cost_usd,
    )
