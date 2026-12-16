"""Deterministic image checks. They run before any model sees an image, and their verdict
always stands: a model can add failures, never remove one."""

from __future__ import annotations

from shotwright.schemas import CheckResult, CheckSettings
from shotwright.tools.checks.background import (
    BACKGROUNDS,
    BackgroundSpec,
    check_background,
    expected_background,
)
from shotwright.tools.checks.exposure import check_exposure
from shotwright.tools.checks.imaging import check_size, decode
from shotwright.tools.checks.subject import Subject, check_fill, check_margin, find_subject
from shotwright.tools.checks.text import (
    RapidOcrDetector,
    TextDetector,
    TextHit,
    check_text,
    closeup,
    default_detector,
    text_level,
)


def run_checks(
    data: bytes,
    *,
    prompt: str,
    size: int,
    settings: CheckSettings | None = None,
    detector: TextDetector | None = None,
) -> list[CheckResult]:
    """Run every code check on one image, in `CHECK_NAMES` order, and report them all.

    An image that can't be decoded gets a single failed `decode` result.
    """
    settings = settings or CheckSettings()
    pixels, decoded = decode(data)
    if pixels is None:
        return [decoded]
    subject = find_subject(pixels, settings)
    results = [
        decoded,
        check_size(pixels, size),
        check_background(
            pixels, expected_background(prompt, settings.background), settings, subject.mask
        ),
        check_margin(subject, settings),
        check_fill(subject, settings),
        check_text(pixels, detector or default_detector(), settings, subject),
        check_exposure(pixels, subject, settings),
    ]
    return results


def passed(results: list[CheckResult]) -> bool:
    """True only when every check passed."""
    return all(result.passed for result in results)


__all__ = [
    "BACKGROUNDS",
    "BackgroundSpec",
    "RapidOcrDetector",
    "Subject",
    "TextDetector",
    "TextHit",
    "check_background",
    "check_exposure",
    "check_fill",
    "check_margin",
    "check_size",
    "check_text",
    "closeup",
    "decode",
    "default_detector",
    "expected_background",
    "find_subject",
    "passed",
    "run_checks",
    "text_level",
]
