"""Synthetic "good" product photos: shaded produce-like shapes on a plain background.

Deterministic for a given seed. They stand in for real approved images when testing the
checks and building the planted-defect set without paying for generation.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass

import numpy as np
from PIL import Image

from shotwright.tools.checks import BACKGROUNDS

# Vivid, natural produce colours (never clipped: every channel stays below 240).
PALETTE = [
    (196, 32, 44),  # red apple
    (236, 190, 30),  # banana yellow
    (232, 118, 22),  # orange
    (86, 158, 46),  # green pepper
    (104, 42, 116),  # plum
    (168, 102, 48),  # bread crust
    (222, 70, 60),  # tomato
]
NOUNS = ["apple", "lemon", "orange", "pepper", "plum", "bun", "tomato"]


@dataclass(frozen=True)
class SyntheticImage:
    name: str
    image: Image.Image
    prompt: str
    background: str


def _cluster(rng: random.Random) -> list[tuple[float, float, float, float, int]]:
    """Items as (cx, cy, rx, ry, palette index) in unit coordinates, touching each other."""
    count = rng.randint(1, 4)
    items = [(0.0, 0.0, rng.uniform(0.85, 1.15), rng.uniform(0.85, 1.15), rng.randrange(7))]
    while len(items) < count:
        anchor = items[rng.randrange(len(items))]
        rx, ry = rng.uniform(0.6, 1.0), rng.uniform(0.6, 1.0)
        angle = rng.uniform(0, 2 * math.pi)
        reach = 0.8 * (max(anchor[2], anchor[3]) + max(rx, ry))
        cx, cy = anchor[0] + reach * math.cos(angle), anchor[1] + reach * math.sin(angle)
        items.append((cx, cy, rx, ry, rng.randrange(7)))
    return items


def render_good(seed: int, size: int = 1024) -> SyntheticImage:
    """A centred group of shaded items with a soft shadow, spanning 58-74% of the frame."""
    rng = random.Random(seed)
    noise = np.random.default_rng(seed)
    background = "light_grey" if seed % 5 == 4 else "white"
    bg = np.array(BACKGROUNDS[background], dtype=np.float32)
    items = _cluster(rng)

    left = min(cx - rx for cx, _, rx, _, _ in items)
    right = max(cx + rx for cx, _, rx, _, _ in items)
    top = min(cy - ry for _, cy, _, ry, _ in items)
    bottom = max(cy + ry for _, cy, _, ry, _ in items)
    scale = rng.uniform(0.58, 0.74) * size / max(right - left, bottom - top)
    off_x = size / 2 - scale * (left + right) / 2 + rng.uniform(-0.03, 0.03) * size
    off_y = size / 2 - scale * (top + bottom) / 2 + rng.uniform(-0.03, 0.03) * size

    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    canvas = np.broadcast_to(bg, (size, size, 3)).copy()

    # Soft shadow under the group (darker than the background by at most 24 levels).
    shadow_cx = off_x + scale * (left + right) / 2
    shadow_cy = off_y + scale * bottom - 0.01 * size
    sx, sy = 0.45 * scale * (right - left), 0.045 * size
    falloff = np.exp(-(((xx - shadow_cx) / sx) ** 2 + ((yy - shadow_cy) / sy) ** 2))
    canvas -= 24 * falloff[..., None]

    for cx, cy, rx, ry, colour in items:
        px, py, prx, pry = off_x + scale * cx, off_y + scale * cy, scale * rx, scale * ry
        dist = np.sqrt(((xx - px) / prx) ** 2 + ((yy - py) / pry) ** 2)
        alpha = np.clip((1 - dist) * min(prx, pry), 0, 1)[..., None]  # 1-px soft edge
        light = np.sqrt(((xx - px + 0.35 * prx) / prx) ** 2 + ((yy - py + 0.35 * pry) / pry) ** 2)
        shade = (1.12 - 0.6 * np.clip(light / 1.35, 0, 1))[..., None]
        colour_px = np.clip(np.array(PALETTE[colour], dtype=np.float32) * shade, 0, 238)
        spot = np.exp(-((light / 0.18) ** 2))[..., None] * 0.55
        colour_px = colour_px * (1 - spot) + 236 * spot
        canvas = canvas * (1 - alpha) + colour_px * alpha

    canvas += noise.normal(0, 1.2, canvas.shape)
    image = Image.fromarray(np.clip(canvas, 0, 255).astype(np.uint8), "RGB")
    names = sorted({NOUNS[c] for *_, c in items})
    colour_name = background.replace("_", " ")
    prompt = (
        f"A group of {len(items)} fresh {' and '.join(names)} items on a pure {colour_name} "
        "background. Soft studio light, a gentle shadow beneath. The group fills about 70% of "
        "the frame, centred. No text."
    ).replace("pure light grey", "light grey")
    return SyntheticImage(
        name=f"synthetic-{seed:03d}", image=image, prompt=prompt, background=background
    )
