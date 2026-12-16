"""Exposure check: the subject is neither dark and muddy nor blown out."""

from __future__ import annotations

import numpy as np

from shotwright.schemas import CheckResult, CheckSettings
from shotwright.tools.checks.subject import Subject

_MIN_SUBJECT_PIXELS = 500


def check_exposure(pixels: np.ndarray, subject: Subject, settings: CheckSettings) -> CheckResult:
    """On subject pixels: median brightness not too dark, enough brightness range (not flat
    or muddy), and not too many pixels with a channel clipped at 255.

    Brightness is the HSV value (the largest channel), not luminance: luminance would call a
    vivid red both dark and flat, since red contributes little to it.
    """
    selected = pixels[subject.mask]
    if selected.shape[0] < _MIN_SUBJECT_PIXELS:
        return CheckResult(
            name="exposure", passed=True, applicable=False, detail="no subject to measure"
        )
    brightness = selected.max(axis=1).astype(np.float32)
    value = float(np.median(brightness))
    low, high = (float(v) for v in np.percentile(brightness, [5, 95]))
    clipped = float((selected.max(axis=1) >= 254).mean())
    problems = []
    if value < settings.dark_value_max:
        problems.append(f"too dark (median brightness {value:.0f} < {settings.dark_value_max:.0f})")
    if high - low < settings.min_contrast:
        problems.append(
            f"flat or muddy (tonal range {high - low:.0f} < {settings.min_contrast:.0f})"
        )
    if clipped > settings.clipped_max_fraction:
        problems.append(
            f"blown out ({clipped:.0%} of subject pixels clipped; "
            f"max {settings.clipped_max_fraction:.0%})"
        )
    detail = f"brightness {value:.0f}, range {high - low:.0f}, clipped {clipped:.0%}"
    if problems:
        return CheckResult(name="exposure", passed=False, detail="; ".join(problems))
    return CheckResult(name="exposure", passed=True, detail=detail)
