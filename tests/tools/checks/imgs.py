"""Helpers for building test images as arrays (imported by the check tests)."""

from __future__ import annotations

import io

import numpy as np
from PIL import Image


def canvas(size: int = 400, colour=(255, 255, 255)) -> np.ndarray:
    return np.full((size, size, 3), colour, dtype=np.uint8)


def gradient_box(
    img: np.ndarray, top: int, left: int, bottom: int, right: int, colour=(200, 40, 40)
) -> np.ndarray:
    """A shaded rectangle (a stand-in subject with real tonal range)."""
    h = bottom - top
    shade = np.linspace(1.15, 0.55, h)[:, None, None]
    block = np.clip(np.array(colour, dtype=np.float32) * shade, 0, 240)
    img[top:bottom, left:right] = block.astype(np.uint8)
    return img


def to_png(img: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(img, "RGB").save(buf, "PNG")
    return buf.getvalue()
