"""The job.yaml schema."""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from shotwright.schemas import JobConfig, default_style_instruction

MINIMAL = {"name": "Spring Catalog", "csv": "p.csv", "references": {"products": "r.jpg"}}

EXPECTED_STYLE = (
    "Match the reference photo's lighting, camera angle, soft shadow and colour treatment. "
    "Do not copy its objects or layout. Item colours vivid, natural and true to life, as in a "
    "professional food photograph; no washed-out, dull or oversaturated colour. Square 1:1."
)


def test_defaults() -> None:
    job = JobConfig.model_validate(MINIMAL)
    assert job.image.size == "1024x1024" and job.image.pixels == 1024
    assert job.output.format == "auto" and job.output.quality == 90
    assert job.generation.concurrency == 3
    assert job.generation.max_regenerations == 2
    assert job.generation.max_cost_usd == 10.0
    assert job.columns.prompt == "prompt"
    assert job.slug == "spring-catalog"


def test_default_style_instruction_is_exact() -> None:
    assert default_style_instruction() == EXPECTED_STYLE
    assert JobConfig.model_validate(MINIMAL).style_instruction == EXPECTED_STYLE


def test_custom_style_instruction_is_kept_verbatim() -> None:
    text = "  Keep the light soft.  "
    assert (
        JobConfig.model_validate({**MINIMAL, "style_instruction": text}).style_instruction == text
    )


@pytest.mark.parametrize(
    "patch",
    [
        {"image": {"size": "1024x1536"}},  # not square
        {"image": {"size": "128x128"}},  # too small
        {"image": {"size": "big"}},
        {"output": {"format": "gif"}},
        {"output": {"quality": 0}},
        {"generation": {"concurrency": 0}},
        {"generation": {"max_regenerations": -1}},
        {"generation": {"max_cost_usd": 0}},
        {"references": {}},
        {"style_instruction": "   "},
        {"name": "../escape"},
        {"name": ""},
        {"unknown_key": 1},
        {"image": {"size": "1024x1024", "sise": 1}},
    ],
)
def test_invalid_settings_are_rejected(patch: dict) -> None:
    with pytest.raises(ValidationError):
        JobConfig.model_validate({**MINIMAL, **patch})


def test_paths_are_paths() -> None:
    job = JobConfig.model_validate(MINIMAL)
    assert job.csv == Path("p.csv")
    assert job.references["products"] == Path("r.jpg")


def test_check_settings_defaults_and_limits() -> None:
    checks = JobConfig.model_validate(MINIMAL).checks
    assert (checks.margin_min, checks.fill_min, checks.fill_max) == (0.04, 0.45, 0.85)
    assert checks.background == "auto"
    with pytest.raises(ValidationError, match="fill_min must be below fill_max"):
        JobConfig.model_validate({**MINIMAL, "checks": {"fill_min": 0.9, "fill_max": 0.8}})
    with pytest.raises(ValidationError):
        JobConfig.model_validate({**MINIMAL, "checks": {"background": "beige"}})


def test_reframe_is_on_by_default_and_takes_a_bool_or_a_mapping() -> None:
    job = JobConfig.model_validate(MINIMAL)
    assert job.reframe.enabled and job.reframe.target_fill == 0.70
    assert job.reframe.min_subject_px == 512 and job.reframe.edge_clearance == 0.005
    assert not JobConfig.model_validate({**MINIMAL, "reframe": False}).reframe.enabled
    custom = JobConfig.model_validate({**MINIMAL, "reframe": {"target_fill": 0.6}})
    assert custom.reframe.enabled and custom.reframe.target_fill == 0.6


@pytest.mark.parametrize(
    "patch",
    [
        {"reframe": {"target_fill": 0.9}},  # above fill_max: the result would fail fill
        {"reframe": {"target_fill": 0.4}},  # below fill_min
        {"reframe": {"target_fill": 0.8}, "checks": {"margin_min": 0.15}},  # no margin left
        {"reframe": {"unknown": 1}},
    ],
)
def test_a_reframe_target_the_checks_would_fail_is_rejected(patch: dict) -> None:
    with pytest.raises(ValidationError):
        JobConfig.model_validate({**MINIMAL, **patch})
