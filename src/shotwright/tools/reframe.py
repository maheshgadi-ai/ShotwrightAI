"""Reframing: shrink and re-centre an intact image that is framed too tightly.

Image models often fill 90% of the frame when a prompt asks for 70%. When that is the only
fault, the image is shrunk and centred on a canvas of its own background colour instead of
being paid for again. Reframing never fixes anything else:

- only the margin and fill checks may have failed, and fill only for being too large;
- the border must be uniform (the background check, if it applies, has passed);
- no subject pixels may come within `edge_clearance` of an edge: an item that reaches the
  edge may be cut off there, and shrinking would only show the cut.

The whole image is scaled, shadow included, and pasted with a feathered edge that lies only
in the verified-uniform border, so no seam shows. The caller re-runs every code check on the
result; reframing itself proves nothing.
"""

from __future__ import annotations

import hashlib
import io
from dataclasses import dataclass
from typing import Literal

import numpy as np
from PIL import Image

from shotwright.schemas import (
    Attempt,
    CheckResult,
    CheckSettings,
    ReframeRecord,
    ReframeSettings,
    RunState,
)
from shotwright.tools.checks import Subject, decode, find_subject
from shotwright.tools.checks.imaging import border_pixels, channel_distance
from shotwright.tools.checks.subject import fill_fraction, margins
from shotwright.tools.paths import atomic_write
from shotwright.tools.run_store import ATTEMPTS_DIR, RunStateError, RunStore

REFRAMABLE_CHECKS = frozenset({"margin", "fill"})


@dataclass(frozen=True)
class ReframePlan:
    """Whether an image can be reframed, why not if it can't, and how if it can."""

    ok: bool
    reason: str
    scale: float = 1.0
    fill_before: float = 0.0
    fill_after: float = 0.0


@dataclass(frozen=True)
class ReframeOutcome:
    plan: ReframePlan
    data: bytes | None = None  # the reframed PNG, when the plan was carried out


def plan_reframe(
    pixels: np.ndarray,
    results: list[CheckResult],
    checks: CheckSettings,
    settings: ReframeSettings,
    subject: Subject | None = None,
    *,
    normalize: bool = False,
) -> ReframePlan:
    """Decide from the image and its code-check results; never looks at `settings.enabled`.

    A failing image is repaired. A passing one is only normalized (with `normalize`): shrunk
    when its fill is above `target_fill + fill_band`. Both follow the same safety rules."""
    failed = {r.name for r in results if not r.passed}
    if not failed and not normalize:
        return ReframePlan(False, "every check passed; nothing to reframe")
    others = sorted(failed - REFRAMABLE_CHECKS)
    if others or any(r.source != "code" for r in results if not r.passed):
        return ReframePlan(False, f"other checks failed: {', '.join(others) or 'inspector'}")
    subject = subject or find_subject(pixels, checks)
    if not subject.found:
        return ReframePlan(False, "no subject found")
    fill = fill_fraction(subject)
    if not failed and fill <= settings.target_fill + settings.fill_band:
        return ReframePlan(False, f"fill {fill:.0%} is within the target band", 1.0, fill, fill)
    if fill < checks.fill_min:
        return ReframePlan(False, f"subject too small ({fill:.0%}); reframing only shrinks")
    side = pixels.shape[0]
    near = _near_edge(subject, settings.edge_clearance)
    if near:
        return ReframePlan(
            False, f"subject reaches the {' and '.join(near)} edge; it may be cut off", 1.0, fill
        )
    uneven = _uneven_border(pixels, subject, checks)
    if uneven:
        return ReframePlan(False, uneven, 1.0, fill)
    scale = min(1.0, settings.target_fill / fill)
    after = fill * scale
    if after * side < settings.min_subject_px:
        return ReframePlan(
            False,
            f"the subject would be only {after * side:.0f} px "
            f"(minimum {settings.min_subject_px} px)",
            scale,
            fill,
            after,
        )
    return ReframePlan(
        True, f"scale {scale:.2f}: fill {fill:.0%} -> {after:.0%}", scale, fill, after
    )


def _near_edge(subject: Subject, clearance: float) -> list[str]:
    """Sides the subject comes within `clearance` of: by its bounding box, or by any
    handful of subject pixels in the outer band (a thin stem the box ignores)."""
    near = [side for side, value in margins(subject).items() if value < clearance]
    mask = subject.mask
    height, width = mask.shape
    band = max(2, round(min(height, width) * clearance))
    noise = max(3, round(0.005 * min(height, width)))
    strips = {
        "top": mask[:band, :],
        "bottom": mask[-band:, :],
        "left": mask[:, :band],
        "right": mask[:, -band:],
    }
    near += [s for s, strip in strips.items() if s not in near and int(strip.sum()) >= noise]
    return near


def _uneven_border(pixels: np.ndarray, subject: Subject, checks: CheckSettings) -> str | None:
    """A reason the border isn't one plain colour, or None if it is."""
    border = border_pixels(pixels, checks.border_fraction, subject.mask)
    if border.shape[0] < 0.5 * border_pixels(pixels, checks.border_fraction).shape[0]:
        return "the subject covers too much of the border"
    match = float(
        (channel_distance(border, subject.background) <= checks.background_tolerance).mean()
    )
    texture = float(border.astype(np.float32).std(axis=0).max())
    if match < checks.background_min_match or texture > checks.background_max_std:
        return f"border is not one plain colour ({match:.0%} uniform, std {texture:.1f})"
    return None


def apply_reframe(
    pixels: np.ndarray, subject: Subject, plan: ReframePlan, checks: CheckSettings
) -> np.ndarray:
    """Scale the whole image by `plan.scale`, centre the subject on a canvas of the measured
    background colour, and blend the pasted edge over a few border pixels."""
    assert subject.bbox is not None
    side = pixels.shape[0]
    top, left, bottom, right = subject.bbox
    scaled_side = max(1, round(side * plan.scale))
    scaled = Image.fromarray(pixels).resize((scaled_side, scaled_side), Image.Resampling.LANCZOS)
    factor = scaled_side / side
    # Offset that puts the subject's box centre on the canvas centre.
    dx = round(side / 2 - (left + right) / 2 * factor)
    dy = round(side / 2 - (top + bottom) / 2 * factor)
    # Feather only where the original is verified background: inside the border band and
    # short of the subject.
    band = max(1, round(side * checks.border_fraction))
    nearest = min(top, left, side - bottom, side - right)
    feather = max(1, round(min(band, nearest - 1) * factor))
    alpha = Image.fromarray(_feather_mask(scaled_side, feather))
    canvas = Image.new("RGB", (side, side), subject.background)
    canvas.paste(scaled, (dx, dy), alpha)
    return np.asarray(canvas)


def _feather_mask(side: int, feather: int) -> np.ndarray:
    """Opaque inside, ramping linearly to transparent over `feather` pixels at each edge."""
    ramp = np.clip((np.arange(side) + 0.5) / feather, 0, 1)
    ramp = np.minimum(ramp, ramp[::-1])
    return (np.minimum.outer(ramp, ramp) * 255).round().astype(np.uint8)


def reframe_image(
    data: bytes,
    results: list[CheckResult],
    checks: CheckSettings,
    settings: ReframeSettings,
    *,
    normalize: bool = False,
) -> ReframeOutcome:
    """Plan a reframe for an image and its code-check results; carry it out (as PNG) only
    if the plan is ok and reframing is enabled."""
    pixels, _ = decode(data)
    if pixels is None:
        return ReframeOutcome(ReframePlan(False, "image cannot be decoded"))
    subject = find_subject(pixels, checks)
    plan = plan_reframe(pixels, results, checks, settings, subject, normalize=normalize)
    if not plan.ok or not settings.enabled:
        return ReframeOutcome(plan)
    out = apply_reframe(pixels, subject, plan, checks)
    buffer = io.BytesIO()
    Image.fromarray(out).save(buffer, "PNG")
    return ReframeOutcome(plan, buffer.getvalue())


def save_reframed(
    store: RunStore,
    no: int,
    index: int,
    outcome: ReframeOutcome,
    before: list[CheckResult],
    *,
    reason: Literal["repair", "normalize"] = "repair",
) -> Attempt:
    """Save a reframed image beside the paid original and point the attempt at it.

    The original stays on disk, named in the attempt's `reframe` record with the code checks
    it failed. The image is written before the state, so a crash in between leaves the
    attempt on its original, to be checked (and reframed) again.
    """
    attempt = store.attempt(no, index)
    if outcome.data is None or attempt.image_file is None or attempt.reframe is not None:
        raise RunStateError(f"Row {no} attempt {index} has nothing to reframe")
    rel = f"{ATTEMPTS_DIR}/{no}-{index}-reframed.png"
    atomic_write(store.run_dir / rel, outcome.data, root=store.run_dir)
    plan = outcome.plan
    record = ReframeRecord(
        reason=reason,
        original_file=attempt.image_file,
        original_sha256=attempt.image_sha256 or "",
        scale=plan.scale,
        fill_before=plan.fill_before,
        fill_after=plan.fill_after,
        checks_before=[c for c in before if c.source == "code"],
    )
    digest = hashlib.sha256(outcome.data).hexdigest()

    def change(state: RunState) -> None:
        a = state.row(no).attempts[index - 1]
        a.reframe, a.image_file, a.image_sha256, a.reframable = record, rel, digest, True

    store.edit(change)
    return store.attempt(no, index)


__all__ = [
    "REFRAMABLE_CHECKS",
    "ReframeOutcome",
    "ReframePlan",
    "apply_reframe",
    "plan_reframe",
    "reframe_image",
    "save_reframed",
]
