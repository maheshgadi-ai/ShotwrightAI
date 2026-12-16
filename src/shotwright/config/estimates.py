"""Assumptions behind pre-run cost estimates (the `estimates:` section of generator.yaml)."""

from __future__ import annotations

from pathlib import Path

import yaml
from agentkit.config import ConfigurationError
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from shotwright.config.routing import GENERATOR_PATH


class CostAssumptions(BaseModel):
    """Token counts and rates the estimate uses where providers publish none."""

    model_config = ConfigDict(extra="forbid")

    output_tokens_1024: dict[str, int]  # per quality, for a 1024x1024 image
    reference_input_tokens: int = Field(ge=0)
    prompt_text_tokens: int = Field(ge=0)
    first_try_failure_rate: float = Field(ge=0, lt=1)
    code_pass_rate: float = Field(ge=0, le=1)
    inspector_failure_rate: float = Field(ge=0, le=1)  # until enough inspections are measured
    inspector_text_tokens: int = Field(ge=0)
    inspector_output_tokens: int = Field(ge=0)
    analyst_text_tokens: int = Field(ge=0)
    analyst_output_tokens: int = Field(ge=0)
    judge_image_tokens: int = Field(default=800, ge=0)
    judge_text_tokens: int = Field(default=900, ge=0)
    judge_output_tokens: int = Field(default=600, ge=0)

    def output_tokens(self, quality: str, pixels: int) -> int:
        """Output tokens for a square image of `pixels` per side, scaled by area."""
        if quality not in self.output_tokens_1024:
            raise ConfigurationError(f"No output token estimate for quality {quality!r}")
        return round(self.output_tokens_1024[quality] * (pixels / 1024) ** 2)


def load_cost_assumptions(path: Path = GENERATOR_PATH) -> CostAssumptions:
    """Read the `estimates:` section.

    Raises:
        ConfigurationError: If it is missing or invalid.
    """
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        return CostAssumptions.model_validate(data["estimates"])
    except (KeyError, TypeError, yaml.YAMLError, ValidationError) as exc:
        raise ConfigurationError(f"Invalid cost estimates in {path}: {exc}") from exc
