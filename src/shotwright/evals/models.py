"""The models an evaluation uses, on one router capped at the evaluation's budget."""

from __future__ import annotations

from dataclasses import dataclass

from agentkit.llm import ModelRouter, RunUsage

from shotwright.agents.generator import Generator
from shotwright.agents.inspector import Inspector
from shotwright.agents.judge import Judge
from shotwright.agents.style_analyst import StyleAnalyst
from shotwright.config import Settings, resolve_roles
from shotwright.llm import ImageProvider, build_image_provider, build_router
from shotwright.schemas import JobConfig


@dataclass
class EvalModels:
    inspector: Inspector
    analyst: StyleAnalyst
    judge: Judge
    provider: ImageProvider
    usage: RunUsage

    def generator(self, job: JobConfig) -> Generator:
        return Generator(
            self.provider, style_instruction=job.style_instruction, size=job.image.size
        )

    @classmethod
    def on_router(cls, router: ModelRouter, provider: ImageProvider) -> EvalModels:
        return cls(Inspector(router), StyleAnalyst(router), Judge(router), provider, router.usage)


def build_eval_models(settings: Settings, profile: str, budget: float) -> EvalModels:
    """Every evaluation role for `profile`, sharing one router capped at `budget`."""
    _, generator_spec = resolve_roles(profile, settings)
    router = build_router(settings, profile=profile, max_cost_usd=budget)
    return EvalModels.on_router(router, build_image_provider(router, generator_spec))
