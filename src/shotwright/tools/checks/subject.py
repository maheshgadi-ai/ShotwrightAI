"""Find the subject (pixels unlike the background) and check its margins and fill."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from shotwright.schemas import CheckResult, CheckSettings
from shotwright.tools.checks.imaging import border_pixels, channel_distance


@dataclass(frozen=True)
class Subject:
    """The subject mask and its bounding box (top, left, bottom, right; exclusive ends)."""

    mask: np.ndarray
    background: tuple[int, int, int]
    bbox: tuple[int, int, int, int] | None

    @property
    def found(self) -> bool:
        return self.bbox is not None


def find_subject(pixels: np.ndarray, settings: CheckSettings) -> Subject:
    """Segment against the border's median colour, so margins and fill are measured even
    when the background itself is the wrong colour.

    A row or column belongs to the bounding box only if enough of its pixels are subject,
    so isolated specks of noise don't stretch it.
    """
    median = np.median(border_pixels(pixels, 0.02), axis=0)
    background = (int(median[0]), int(median[1]), int(median[2]))
    mask = channel_distance(pixels, background) > settings.subject_threshold
    height, width = mask.shape
    min_pixels = max(3, round(0.005 * min(height, width)))  # 5 px at 1024
    rows = np.flatnonzero(mask.sum(axis=1) >= min_pixels)
    cols = np.flatnonzero(mask.sum(axis=0) >= min_pixels)
    if rows.size == 0 or cols.size == 0:
        return Subject(mask, background, None)
    bbox = (int(rows[0]), int(cols[0]), int(rows[-1]) + 1, int(cols[-1]) + 1)
    return Subject(mask, background, bbox)


def margins(subject: Subject) -> dict[str, float]:
    """Space between the subject and each edge, as a fraction of the frame side."""
    assert subject.bbox is not None
    height, width = subject.mask.shape
    top, left, bottom, right = subject.bbox
    return {
        "left": left / width,
        "top": top / height,
        "right": (width - right) / width,
        "bottom": (height - bottom) / height,
    }


def check_margin(subject: Subject, settings: CheckSettings) -> CheckResult:
    """At least `margin_min` of clear space on all four sides; nothing touches an edge."""
    if not subject.found:
        return CheckResult(name="margin", passed=False, detail="no subject found")
    found = margins(subject)
    touching = [side for side, value in found.items() if value == 0]
    tight = [
        f"{side} {value:.1%}" for side, value in found.items() if 0 < value < settings.margin_min
    ]
    summary = ", ".join(f"{side} {value:.1%}" for side, value in found.items())
    if touching or tight:
        parts = [f"touches the {' and '.join(touching)} edge"] if touching else []
        parts += [f"too close: {', '.join(tight)}"] if tight else []
        return CheckResult(
            name="margin",
            passed=False,
            detail=f"{'; '.join(parts)} (minimum {settings.margin_min:.0%})",
        )
    return CheckResult(name="margin", passed=True, detail=summary)


def fill_fraction(subject: Subject) -> float:
    """The subject's longer bounding-box side as a fraction of the frame side."""
    assert subject.bbox is not None
    height, width = subject.mask.shape
    top, left, bottom, right = subject.bbox
    return max((bottom - top) / height, (right - left) / width)


def check_fill(subject: Subject, settings: CheckSettings) -> CheckResult:
    """The subject spans `fill_min`..`fill_max` of the frame (its longer side)."""
    if not subject.found:
        return CheckResult(name="fill", passed=False, detail="no subject found")
    fill = fill_fraction(subject)
    coverage = float(subject.mask.mean())
    detail = (
        f"spans {fill:.0%} of the frame (allowed {settings.fill_min:.0%}-"
        f"{settings.fill_max:.0%}); covers {coverage:.0%} of the pixels"
    )
    if fill < settings.fill_min:
        return CheckResult(name="fill", passed=False, detail=f"too small: {detail}")
    if fill > settings.fill_max:
        return CheckResult(name="fill", passed=False, detail=f"too large: {detail}")
    return CheckResult(name="fill", passed=True, detail=detail)
