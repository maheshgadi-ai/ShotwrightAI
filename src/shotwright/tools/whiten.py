"""Whiten an exported image's background: the measured background colour becomes pure white.

Image models rarely deliver a true #FFFFFF: the "white" background is usually 245-253 and
slightly tinted, which shows as a grey box on a white web page. On export only (the stored
attempts are never changed), each channel goes through a smooth tone curve:

    x <= knee           unchanged (the shadow's body and anything darker)
    knee < x < bg       a cubic that leaves the knee with slope 1 and reaches 255 at the
                        background level with slope 0, so there is no hard clip or kink
    x >= bg             255

where `knee = bg - WHITEN_RANGE`. The subject is never changed: it is the subject mask the
checks use, widened to the filled convex outline of each item (or touching group), because
clear glass, milk or a white plate can be as bright as the background and leave holes and
gaps in the mask. Outside it, the curve fades in over a few pixels, so nothing shows where it
stops. The shadow's body lies below the knee and keeps its depth. A background that isn't
near-white (a grey or black backdrop the prompt asked for) is left alone.
"""

from __future__ import annotations

import io

import cv2
import numpy as np
from PIL import Image

from shotwright.schemas import CheckSettings
from shotwright.tools.checks import decode, find_subject
from shotwright.tools.checks.imaging import border_pixels, channel_distance

WHITEN_RANGE = 16  # levels below the background over which the curve eases in
SEAL_FRACTION = 0.015  # gaps between parts of an item up to this share of the side are closed
WHITE_PERCENTILE = 0.5  # of the plain border, per channel: the level that becomes 255
FEATHER_FRACTION = 0.01  # the curve fades in over this share of the side, away from the subject


def tone_curve(background: int, span: int = WHITEN_RANGE, white: int | None = None) -> np.ndarray:
    """A 256-entry lookup table: identity up to the knee (`background - span`), 255 from
    `white` (default: the background level itself) up."""
    x = np.arange(256, dtype=np.float64)
    knee = max(0, background - span)
    background = background if white is None else max(knee + span // 4, min(white, background))
    if background >= 255:
        return x.astype(np.uint8)
    width = background - knee
    t = np.clip((x - knee) / width, 0.0, 1.0)
    rise = 255.0 - knee
    # Cubic Hermite from (knee, knee, slope 1) to (bg, 255, slope 0), in units of t.
    # Monotone, since the rise (255 - knee) is never less than the width.
    h10, h01 = t**3 - 2 * t**2 + t, -2 * t**3 + 3 * t**2
    eased = knee + width * h10 + rise * h01
    curve = np.where(x <= knee, x, np.where(x >= background, 255.0, eased))
    return np.clip(np.round(curve), 0, 255).astype(np.uint8)


def whiten_pixels(pixels: np.ndarray, checks: CheckSettings) -> np.ndarray:
    """The image with its near-white background mapped to 255; unchanged otherwise."""
    subject = find_subject(pixels, checks)
    background = subject.background
    if channel_distance(np.array([background], dtype=np.uint8), (255, 255, 255))[0] > (
        checks.background_tolerance
    ):
        return pixels  # not a white background: nothing to whiten
    weight = background_weight(subject.mask)
    # The white point is the low end of the plain border, not its median, so the grain
    # around the median reaches 255 as well.
    border = border_pixels(pixels, checks.border_fraction, protected_region(subject.mask))
    whites = np.percentile(border, WHITE_PERCENTILE, axis=0) if border.size else background
    out = pixels.astype(np.float32)
    for channel, level in enumerate(background):
        plane = pixels[..., channel]
        curve = tone_curve(level, white=int(whites[channel]))
        curved = curve[plane].astype(np.float32)
        out[..., channel] = plane + weight * (curved - plane)
    return np.clip(np.round(out), 0, 255).astype(np.uint8)


def protected_region(subject_mask: np.ndarray) -> np.ndarray:
    """The subject as a set of filled convex outlines, one per item or touching group.

    Clear glass, white milk or a white plate can be as bright as the background, so the
    subject mask has holes and gaps there; the hull of each outline covers them."""
    side = max(3, round(min(subject_mask.shape) * SEAL_FRACTION) | 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (side, side))
    sealed = cv2.morphologyEx(subject_mask.astype(np.uint8), cv2.MORPH_CLOSE, kernel)
    contours, _ = cv2.findContours(sealed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    region = np.zeros(subject_mask.shape, dtype=np.uint8)
    for contour in contours:
        cv2.fillPoly(region, [cv2.convexHull(contour)], 1)
    return region.astype(bool) | subject_mask


def background_weight(subject_mask: np.ndarray) -> np.ndarray:
    """How much of the tone curve each pixel gets: 0 on the subject (never changed), rising
    to 1 over `FEATHER_FRACTION` of the side away from it, so no edge shows where it stops."""
    protected = protected_region(subject_mask)
    distance = cv2.distanceTransform((~protected).astype(np.uint8), cv2.DIST_L2, 5)
    feather = max(1.0, min(subject_mask.shape) * FEATHER_FRACTION)
    weight = np.clip(distance / feather, 0.0, 1.0)
    weight[protected] = 0.0
    return weight


def whiten_image(data: bytes, checks: CheckSettings) -> bytes:
    """`whiten_pixels` on encoded image bytes; returns lossless PNG bytes for the encoder."""
    pixels, _ = decode(data)
    if pixels is None:
        return data
    buffer = io.BytesIO()
    Image.fromarray(whiten_pixels(pixels, checks)).save(buffer, "PNG")
    return buffer.getvalue()
