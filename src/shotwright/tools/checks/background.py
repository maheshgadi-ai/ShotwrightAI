"""Background check: the border matches the background colour the prompt asks for.

The colour comes from the prompt ("on a pure white background") unless job.yaml fixes it.
The prompt is only read here, never changed.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np

from shotwright.schemas import CheckResult, CheckSettings
from shotwright.tools.checks.imaging import border_pixels, channel_distance, corner_patches

BACKGROUNDS: dict[str, tuple[int, int, int]] = {
    "white": (255, 255, 255),
    "light_grey": (217, 217, 217),
    "grey": (128, 128, 128),
    "black": (0, 0, 0),
}
# "<colour> [modifiers] background|backdrop"; "off-white" is matched first so that it is
# not mistaken for white (it names no exact colour, so it isn't checked).
_PATTERN = re.compile(
    r"\b(?P<colour>off[- ]white|white|light gr[ae]y|gr[ae]y|black)"
    r"(?:\s+(?:seamless|studio|paper|plain|solid|matte|clean))*\s+(?:background|backdrop)\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class BackgroundSpec:
    name: str
    rgb: tuple[int, int, int]


def expected_background(prompt: str, setting: str = "auto") -> BackgroundSpec | None:
    """The background to check for: fixed by `setting`, else named in the prompt, else None."""
    if setting == "none":
        return None
    if setting != "auto":
        return BackgroundSpec(setting, BACKGROUNDS[setting])
    match = _PATTERN.search(prompt)
    if match is None:
        return None
    colour = match.group("colour").lower().replace("gray", "grey")
    if colour.startswith("off"):
        return None
    name = colour.replace(" ", "_")
    return BackgroundSpec(name, BACKGROUNDS[name])


def check_background(
    pixels: np.ndarray,
    expected: BackgroundSpec | None,
    settings: CheckSettings,
    subject_mask: np.ndarray | None = None,
) -> CheckResult:
    """Border and corner pixels are close to the expected colour and nearly uniform.

    Pixels of the subject itself (`subject_mask`) are left out: an item cut off at the edge
    is a margin failure, not a background one.
    """
    if expected is None:
        return CheckResult(
            name="background",
            passed=True,
            applicable=False,
            detail="no background colour named in the prompt; not checked",
        )
    tol = settings.background_tolerance
    border = border_pixels(pixels, settings.border_fraction, subject_mask)
    if border.shape[0] < 0.25 * border_pixels(pixels, settings.border_fraction).shape[0]:
        return CheckResult(
            name="background", passed=False, detail="the subject covers most of the border"
        )
    match = float((channel_distance(border, expected.rgb) <= tol).mean())
    texture = float(border.astype(np.float32).std(axis=0).max())
    corners = ["top-left", "top-right", "bottom-left", "bottom-right"]
    off_corners = [
        name
        for name, patch in zip(corners, corner_patches(pixels, 0.05, subject_mask), strict=True)
        if patch.size and float(np.median(channel_distance(patch, expected.rgb))) > tol
    ]
    median = tuple(int(v) for v in np.median(border, axis=0))
    problems = []
    if match < settings.background_min_match:
        problems.append(
            f"only {match:.0%} of the border is {expected.name.replace('_', ' ')} "
            f"(need {settings.background_min_match:.0%}); border colour {_hex(median)}"
        )
    if texture > settings.background_max_std:
        problems.append(
            f"border is textured or uneven (std {texture:.1f} > {settings.background_max_std})"
        )
    if off_corners:
        problems.append(f"corners off colour: {', '.join(off_corners)}")
    if problems:
        return CheckResult(name="background", passed=False, detail="; ".join(problems))
    return CheckResult(
        name="background",
        passed=True,
        detail=f"{expected.name.replace('_', ' ')}: {match:.0%} of border within tolerance",
    )


def _hex(rgb: tuple[int, ...]) -> str:
    return "#" + "".join(f"{v:02x}" for v in rgb)
