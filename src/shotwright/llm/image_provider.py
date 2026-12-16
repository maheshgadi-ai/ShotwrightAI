"""The generator's image provider: an interface, and OpenAI's Images API behind it.

A second provider can be added by implementing `ImageProvider` (its client belongs in
mg-agentkit).
"""

from __future__ import annotations

from pathlib import Path
from typing import NamedTuple, Protocol

from agentkit.llm import ModelRouter

from shotwright.config import GeneratorSpec


class ImageResult(NamedTuple):
    data: bytes
    model: str
    cost_usd: float
    input_tokens: int
    output_tokens: int


class ImageProvider(Protocol):
    model: str

    def generate(self, text: str, references: list[Path], *, size: str) -> ImageResult:
        """One image from `text` and style `references` (none: from text alone). Raises
        `BudgetExceeded` if the cap has no room, and `LLMError` if the provider fails."""
        ...


class OpenAIImageProvider:
    """OpenAI's Images API (`/v1/images/edits` with references as input images, or
    `/v1/images/generations` without), through mg-agentkit's image client, which shares the
    router's budget cap, usage and tracing."""

    def __init__(self, router: ModelRouter, spec: GeneratorSpec) -> None:
        self.spec = spec
        self._client = router.image_client(spec.model)
        self.model = self._client.model

    def generate(self, text: str, references: list[Path], *, size: str) -> ImageResult:
        options = {
            "size": size,
            "quality": self.spec.quality,
            "timeout": self.spec.timeout_seconds,
        }
        if references:  # /v1/images/edits, the references as input images
            paths = [str(path) for path in references]
            image = self._client.edit(text, paths, trace_name="generator.image", **options)
        else:  # /v1/images/generations: text alone
            image = self._client.generate(text, trace_name="generator.image", **options)
        return ImageResult(
            image.data,
            image.model,
            image.cost_usd,
            image.usage.input_tokens,
            image.usage.output_tokens,
        )


def build_image_provider(router: ModelRouter, spec: GeneratorSpec) -> ImageProvider:
    """The provider a generator spec names."""
    if spec.provider == "openai":
        return OpenAIImageProvider(router, spec)
    raise ValueError(f"No image provider for {spec.provider!r}")  # pragma: no cover
