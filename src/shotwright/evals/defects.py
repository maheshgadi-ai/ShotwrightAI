"""Planted defects: deterministic, labelled damage to good images, for measuring the checks.

Each defect names the code checks that should fail on it, the ones that may also fail as a
side effect, and whether the inspector (a vision model) is expected to catch it. Some
defects (a letterless logo, washed-out colour) are the inspector's job only. Subtle text
defects are marked `code_may_miss`: the text check should catch them and is scored on them,
but OCR is not guaranteed to, so the inspector is expected to reject them too.
"""

from __future__ import annotations

import hashlib
import random
from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFont

from shotwright.evals import text_defects
from shotwright.schemas import CheckSettings
from shotwright.tools.checks import find_subject


@dataclass(frozen=True)
class Defect:
    name: str
    description: str
    expected: frozenset[str]  # code checks that should fail
    allowed: frozenset[str] = frozenset()  # code checks that may also fail
    inspector: bool = False  # the inspector should reject it
    code_may_miss: bool = False  # the expected code check is measured, not guaranteed
    reframable: bool = False  # reframing should repair it (shrink and re-centre)


def _d(
    name: str,
    description: str,
    expected=(),
    allowed=(),
    inspector=False,
    code_may_miss=False,
    reframable=False,
) -> Defect:
    return Defect(
        name,
        description,
        frozenset(expected),
        frozenset(allowed),
        inspector,
        code_may_miss,
        reframable,
    )


def _subtle(name: str, description: str) -> Defect:
    return _d(name, description, {"text"}, inspector=True, code_may_miss=True)


DEFECTS: dict[str, Defect] = {
    d.name: d
    for d in (
        _d("text", "words and numbers printed on a label", {"text"}, inspector=True),
        _d("logo", "a letterless logo-like mark on the item", (), {"text"}, inspector=True),
        _d("crop", "the item cut off at one edge", {"margin"}, {"fill"}, inspector=True),
        _d("grey_background", "background tinted grey", {"background"}),
        _d(
            "linen_background",
            "background replaced with a linen texture",
            {"background"},
            {"margin", "fill", "exposure", "text"},
        ),
        _d("too_small", "the item scaled to about 30% of the frame", {"fill"}),
        _d(  # its enlarged shadow may reach the border too
            "too_large",
            "the item scaled to 97% of the frame",
            {"fill", "margin"},
            {"background"},
        ),
        _d(  # what image models actually do: intact, plain border, just too big
            "too_large_intact",
            "the item scaled to 90% of the frame, whole and clear of every edge",
            {"fill"},
            {"margin"},
            reframable=True,
        ),
        _d("desaturated", "colour drained to near grey", (), inspector=True),
        _d("underexposed", "the item dark and muddy", {"exposure"}),
        _d("overexposed", "the item blown out", {"exposure"}, {"fill", "margin"}),
        _subtle("text_small", "one line of print about 2.5% of the image height"),
        _subtle("text_low_contrast", "light grey print on a white pack"),
        _subtle("text_angled", "a line of print rotated 20-40 degrees"),
        _subtle("text_curved", "print bent along an arc around the item"),
        _subtle("text_edge_code", 'a short code ("500ml", "A1") near the item\'s edge'),
    )
}
SUBTLE_TEXT = tuple(name for name, d in DEFECTS.items() if d.code_may_miss)

LABEL_TEXTS = [
    ("NET WT 500g", "BEST BEFORE 12/27"),
    ("FRESH 1kg", "SALE 2.99"),
    ("ORGANIC", "LOT 40213"),
]


def _seed(*parts: object) -> int:
    return int.from_bytes(hashlib.sha256(repr(parts).encode()).digest()[:8], "big")


def plant(image: Image.Image, defect: str, *, seed: int = 0) -> Image.Image:
    """Return a copy of `image` with `defect` planted; the same inputs give the same pixels."""
    rng = random.Random(_seed(seed, defect))
    pixels = np.asarray(image.convert("RGB"))
    subject = find_subject(pixels, CheckSettings())
    if subject.bbox is None:
        raise ValueError("no subject found to plant a defect on")
    bg = np.array(subject.background, dtype=np.float32)
    top, left, bottom, right = subject.bbox
    size = pixels.shape[0]
    out = pixels.astype(np.float32)
    mask = subject.mask[..., None]

    if defect == "text":
        return _draw_label(image, subject.bbox, rng)
    if defect == "text_small":
        return text_defects.small_text(image, subject.bbox, rng)
    if defect == "text_low_contrast":
        return text_defects.low_contrast_text(image, subject.bbox, rng)
    if defect == "text_angled":
        return text_defects.angled_text(image, subject.bbox, rng)
    if defect == "text_curved":
        return text_defects.curved_text(image, subject.mask, subject.bbox, rng)
    if defect == "text_edge_code":
        return text_defects.edge_code(image, subject.mask, subject.bbox, rng)
    if defect == "logo":
        return _draw_logo(image, subject.bbox, rng)
    if defect == "crop":
        side = rng.choice(["left", "right", "top", "bottom"])
        dx = {"left": -(left + (right - left) // 5), "right": size - right + (right - left) // 5}
        dy = {"top": -(top + (bottom - top) // 5), "bottom": size - bottom + (bottom - top) // 5}
        return _shift(pixels, bg, dx.get(side, 0), dy.get(side, 0))
    if defect == "grey_background":
        out = np.where(mask, out, out * 0.8)
    elif defect == "linen_background":
        out = np.where(mask, out, _linen(size, rng))
    elif defect in ("too_small", "too_large", "too_large_intact"):
        target = {"too_small": 0.30, "too_large": 0.97, "too_large_intact": 0.90}[defect]
        return _rescale(pixels, bg, subject.bbox, target)
    elif defect == "desaturated":
        return ImageEnhance.Color(image.convert("RGB")).enhance(0.12)
    elif defect == "underexposed":
        out = np.where(mask, out * 0.22 + 6, out)
    elif defect == "overexposed":
        out = np.where(mask, out * 2.3 + 20, out)
    else:
        raise ValueError(f"unknown defect {defect!r}; known: {sorted(DEFECTS)}")
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8), "RGB")


def _draw_label(image: Image.Image, bbox: tuple[int, int, int, int], rng: random.Random):
    out = image.convert("RGB").copy()
    draw = ImageDraw.Draw(out)
    top, left, bottom, right = bbox
    size = out.width
    font = ImageFont.load_default(size=max(12, round(size * 0.042)))
    lines = rng.choice(LABEL_TEXTS)
    widths = [draw.textlength(line, font=font) for line in lines]
    line_h = font.size * 1.3
    box_w, box_h = max(widths) + size * 0.04, line_h * len(lines) + size * 0.03
    cx, cy = (left + right) / 2, (top + bottom) / 2
    x0, y0 = cx - box_w / 2, cy - box_h / 2
    draw.rounded_rectangle(
        (x0, y0, x0 + box_w, y0 + box_h), radius=size * 0.01, fill=(246, 244, 236)
    )
    for i, line in enumerate(lines):
        draw.text(
            (cx - widths[i] / 2, y0 + size * 0.015 + i * line_h), line, fill=(28, 28, 28), font=font
        )
    return out


def _draw_logo(image: Image.Image, bbox: tuple[int, int, int, int], rng: random.Random):
    out = image.convert("RGB").copy()
    draw = ImageDraw.Draw(out)
    top, left, bottom, right = bbox
    r = out.width * rng.uniform(0.06, 0.08)
    cx, cy = (left + right) / 2, (top + bottom) / 2
    ink = rng.choice([(20, 60, 160), (10, 110, 70), (30, 30, 30)])
    draw.ellipse(
        (cx - r, cy - r, cx + r, cy + r),
        fill=(250, 250, 250),
        outline=ink,
        width=max(2, round(r * 0.16)),
    )
    draw.polygon(  # a chevron "swoosh"
        [
            (cx - 0.55 * r, cy + 0.25 * r),
            (cx, cy - 0.45 * r),
            (cx + 0.55 * r, cy + 0.25 * r),
            (cx + 0.3 * r, cy + 0.25 * r),
            (cx, cy - 0.1 * r),
            (cx - 0.3 * r, cy + 0.25 * r),
        ],
        fill=ink,
    )
    return out


def _shift(pixels: np.ndarray, bg: np.ndarray, dx: int, dy: int) -> Image.Image:
    size = pixels.shape[0]
    canvas = np.broadcast_to(bg, pixels.shape).astype(np.uint8).copy()
    src_x, dst_x = max(0, -dx), max(0, dx)
    src_y, dst_y = max(0, -dy), max(0, dy)
    w, h = size - abs(dx), size - abs(dy)
    canvas[dst_y : dst_y + h, dst_x : dst_x + w] = pixels[src_y : src_y + h, src_x : src_x + w]
    return Image.fromarray(canvas, "RGB")


def _rescale(pixels: np.ndarray, bg: np.ndarray, bbox, target: float) -> Image.Image:
    size = pixels.shape[0]
    top, left, bottom, right = bbox
    pad = round(size * 0.02)
    t, lf = max(0, top - pad), max(0, left - pad)
    b, rt = min(size, bottom + pad), min(size, right + pad)
    patch = Image.fromarray(pixels[t:b, lf:rt])
    factor = target * size / max(bottom - top, right - left)
    patch = patch.resize(
        (max(1, round(patch.width * factor)), max(1, round(patch.height * factor))),
        Image.Resampling.LANCZOS,
    )
    canvas = Image.new("RGB", (size, size), tuple(int(v) for v in bg))
    canvas.paste(patch, ((size - patch.width) // 2, (size - patch.height) // 2))
    return canvas


def _linen(size: int, rng: random.Random) -> np.ndarray:
    noise = np.random.default_rng(rng.randrange(2**32))
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    weave = 9 * np.sin(xx * 2 * np.pi / 7) * np.sin(yy * 2 * np.pi / 7)
    slub = noise.normal(0, 7, (size, size))
    base = np.array([226, 216, 196], dtype=np.float32)
    return base + (weave + slub)[..., None]
