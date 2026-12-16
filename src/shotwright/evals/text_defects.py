"""Subtle text defects: the way image models actually slip text into a product photo.

Not big labels: small print, faint grey on a white pack, text bent around a curved surface
or set at an angle, and short codes near an item's edge. OCR catches some of these and
misses others; whatever it misses is the inspector's job.
"""

from __future__ import annotations

import math
import random

import numpy as np
from PIL import Image, ImageDraw, ImageFont

SMALL_TEXTS = ["Net wt 500g", "Best before 12/27", "Product of Spain", "Keep refrigerated"]
CODES = ["500ml", "A1", "250g", "B12", "1kg", "x4"]
Bbox = tuple[int, int, int, int]


def _font(size: int, fraction: float) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    return ImageFont.load_default(size=max(8, round(size * fraction)))


def _ink(pixels: np.ndarray, x: float, y: float) -> tuple[int, int, int]:
    """A dark shade of the item's own colour at (x, y): printed ink, not a sticker."""
    patch = pixels[int(y) - 3 : int(y) + 4, int(x) - 3 : int(x) + 4].reshape(-1, 3)
    red, green, blue = (int(v * 0.3) for v in patch.mean(axis=0))
    return red, green, blue


def small_text(image: Image.Image, bbox: Bbox, rng: random.Random) -> Image.Image:
    """One line of print about 2.5% of the image height, directly on the item."""
    out = image.convert("RGB").copy()
    top, left, bottom, right = bbox
    font = _font(out.height, 0.025)
    text = rng.choice(SMALL_TEXTS)
    draw = ImageDraw.Draw(out)
    width = draw.textlength(text, font=font)
    x = (left + right) / 2 - width / 2
    y = top + (bottom - top) * rng.uniform(0.55, 0.65)
    draw.text((x, y), text, fill=_ink(np.asarray(out), x + width / 2, y), font=font)
    return out


def low_contrast_text(image: Image.Image, bbox: Bbox, rng: random.Random) -> Image.Image:
    """A white pack on the item, with light grey print on it."""
    out = image.convert("RGB").copy()
    top, left, bottom, right = bbox
    size = out.height
    draw = ImageDraw.Draw(out)
    cx, cy = (left + right) / 2, (top + bottom) / 2
    w, h = (right - left) * 0.5, (bottom - top) * 0.36
    draw.rounded_rectangle(
        (cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2), radius=size * 0.012, fill=(248, 248, 246)
    )
    font = _font(size, 0.035)
    grey = rng.choice([(200, 200, 200), (210, 210, 208), (195, 196, 198)])
    for i, line in enumerate(rng.choice([("OAT", "MILK"), ("PURE", "RICE"), ("FRESH", "250g")])):
        tw = draw.textlength(line, font=font)
        draw.text((cx - tw / 2, cy - h / 2 + h * (0.18 + 0.4 * i)), line, fill=grey, font=font)
    return out


def angled_text(image: Image.Image, bbox: Bbox, rng: random.Random) -> Image.Image:
    """A line of print rotated 20-40 degrees, as on a tilted pack."""
    out = image.convert("RGB").copy()
    top, left, bottom, right = bbox
    font = _font(out.height, 0.035)
    text = rng.choice(["ORGANIC 500g", "FARM FRESH", "Net 1kg"])
    layer = Image.new("L", (out.width, out.height // 6), 0)
    ImageDraw.Draw(layer).text((10, 10), text, fill=255, font=font)
    layer = layer.crop(layer.getbbox()).rotate(
        rng.choice([-1, 1]) * rng.uniform(20, 40), expand=True, resample=Image.Resampling.BICUBIC
    )
    cx, cy = (left + right) // 2, (top + bottom) // 2
    pos = (cx - layer.width // 2, cy - layer.height // 2)
    ink = Image.new("RGB", layer.size, _ink(np.asarray(out), cx, cy))
    out.paste(ink, pos, layer)
    return out


def curved_text(image: Image.Image, mask: np.ndarray, bbox: Bbox, rng: random.Random):
    """Print bent along an arc on the item, as around a round fruit or a jar.

    The arc's radius is the largest (of a few tried) whose path stays on the item; letters
    are spaced by their own widths, as real print is.
    """
    out = image.convert("RGB").copy()
    top, left, bottom, right = bbox
    px = max(8, round(out.height * 0.035))
    font = ImageFont.load_default(size=px)
    text = rng.choice(["SWEET & JUICY", "FRESH PICKED", "ORGANIC FARM"])
    widths = [font.getlength(ch) for ch in text]
    cx = (left + right) / 2 + rng.uniform(-0.1, 0.1) * (right - left)
    cy = (top + bottom) / 2 + rng.uniform(-0.1, 0.1) * (bottom - top)
    radius = _radius_on_item(mask, cx, cy, sum(widths), min(right - left, bottom - top))
    colour = _ink(np.asarray(out), cx, cy - radius)
    angle = -math.pi / 2 - sum(widths) / radius / 2  # centred on the top of the arc
    for char, width in zip(text, widths, strict=True):
        mid = angle + width / radius / 2
        glyph = Image.new("L", (px * 2, px * 2), 0)
        ImageDraw.Draw(glyph).text((px // 2, px // 4), char, fill=255, font=font)
        glyph = glyph.rotate(-math.degrees(mid) - 90, resample=Image.Resampling.BICUBIC)
        x = cx + radius * math.cos(mid) - glyph.width / 2
        y = cy + radius * math.sin(mid) - glyph.height / 2
        out.paste(Image.new("RGB", glyph.size, colour), (round(x), round(y)), glyph)
        angle += width / radius
    return out


def _radius_on_item(mask: np.ndarray, cx: float, cy: float, length: float, span: int) -> float:
    """The largest radius (35% down to 15% of the item's span) whose arc stays on the item."""
    for fraction in (0.35, 0.3, 0.25, 0.2, 0.15):
        radius = max(span * fraction, length / math.pi)  # never wrap past a half circle
        half = length / radius / 2
        angles = np.linspace(-math.pi / 2 - half, -math.pi / 2 + half, 24)
        xs = np.clip((cx + radius * np.cos(angles)).astype(int), 0, mask.shape[1] - 1)
        ys = np.clip((cy + radius * np.sin(angles)).astype(int), 0, mask.shape[0] - 1)
        if mask[ys, xs].mean() >= 0.9:
            return radius
    return max(span * 0.15, length / math.pi)


def edge_code(image: Image.Image, mask: np.ndarray, bbox: Bbox, rng: random.Random):
    """A short code ("500ml", "A1") printed just inside the item's edge."""
    out = image.convert("RGB").copy()
    top, _, bottom, _ = bbox
    font = _font(out.height, 0.03)
    text = rng.choice(CODES)
    draw = ImageDraw.Draw(out)
    tw = draw.textlength(text, font=font)
    row = round(top + (bottom - top) * rng.uniform(0.45, 0.6))
    inside = np.flatnonzero(mask[row])
    near_right = rng.random() < 0.5  # else near the left edge of the item
    x = inside[-1] - tw - out.width * 0.02 if near_right else inside[0] + out.width * 0.02
    draw.text((x, row), text, fill=_ink(np.asarray(out), x + tw / 2, row), font=font)
    return out
