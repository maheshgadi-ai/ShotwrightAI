"""Thresholds for the deterministic image checks (`checks:` in job.yaml)."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

BackgroundName = Literal["white", "light_grey", "grey", "black"]

# The checks, in the order they run and are reported.
CHECK_NAMES = ("decode", "size", "background", "margin", "fill", "text", "exposure")


class CheckSettings(BaseModel):
    """Every threshold the code checks use. The defaults suit "pure white, ~70%" prompts."""

    model_config = ConfigDict(extra="forbid")

    # Background: `auto` reads the colour from the prompt ("on a pure white background");
    # `none` turns the background check off.
    background: Literal["auto", "none", "white", "light_grey", "grey", "black"] = "auto"
    border_fraction: float = Field(default=0.02, gt=0, le=0.1)  # border band width
    background_tolerance: int = Field(default=20, ge=1, le=128)  # max channel distance
    background_min_match: float = Field(default=0.97, gt=0, le=1)  # share within tolerance
    background_max_std: float = Field(default=8.0, gt=0)  # texture/noise in the border

    # Subject: pixels further than this (max channel distance) from the background colour.
    subject_threshold: int = Field(default=32, ge=1, le=255)
    margin_min: float = Field(default=0.04, ge=0, lt=0.5)
    # Fill: the subject's longer bounding-box side as a fraction of the frame side.
    fill_min: float = Field(default=0.45, gt=0, le=1)
    fill_max: float = Field(default=0.85, gt=0, le=1)

    # Text, in two levels. A hit fails the image only on strong evidence: high confidence,
    # enough letters or digits, and a box shaped like a line of print. Weaker hits are
    # suspects: they don't fail the image, but the inspector must rule on each one.
    # Hits made only of round glyphs ("00", "Co": round items side by side) are ignored.
    ocr_fail_confidence: float = Field(default=0.9, gt=0, le=1)
    ocr_fail_chars: int = Field(default=3, ge=1)
    ocr_suspect_confidence: float = Field(default=0.5, gt=0, le=1)
    ocr_suspect_chars: int = Field(default=2, ge=1)
    # A text line: shorter box side at least this many pixels (texture reads as slivers),
    # opposite sides near parallel, and a plausible width per character (x box height).
    ocr_line_min_px: int = Field(default=16, ge=1)
    ocr_line_max_skew: float = Field(default=0.3, ge=0)
    ocr_line_char_width_min: float = Field(default=0.1, gt=0)
    ocr_line_char_width_max: float = Field(default=1.2, gt=0)
    ocr_max_suspects: int = Field(default=6, ge=1, le=20)  # sent to the inspector, strongest first
    # Second OCR pass on the subject's crop enlarged to this many pixels (0 turns it off).
    ocr_zoom_side: int = Field(default=1280, ge=0, le=4096)

    # Counts the inspector reports: for a loose group (six carrots, a bunch of grapes) a
    # count off by up to this many is a note, not a failure. A count that is what is sold
    # ("pack of 6", "dozen", "a pair", "two bottles") must be exact.
    count_tolerance: int = Field(default=1, ge=0, le=10)

    # Exposure, on subject pixels only.
    # Median brightness (HSV value: the largest channel) below this is too dark. Value, not
    # luminance, so vivid reds and blues aren't mistaken for dark.
    dark_value_max: float = Field(default=40.0, ge=0, le=255)
    min_contrast: float = Field(default=30.0, ge=0, le=255)  # p95 - p5 brightness below: flat
    clipped_max_fraction: float = Field(default=0.25, gt=0, le=1)  # share with a channel at 255

    @model_validator(mode="after")
    def _ranges(self) -> CheckSettings:
        if self.fill_min >= self.fill_max:
            raise ValueError("fill_min must be below fill_max")
        if self.ocr_suspect_confidence > self.ocr_fail_confidence:
            raise ValueError("ocr_suspect_confidence must not exceed ocr_fail_confidence")
        if self.ocr_line_char_width_min >= self.ocr_line_char_width_max:
            raise ValueError("ocr_line_char_width_min must be below ocr_line_char_width_max")
        return self
