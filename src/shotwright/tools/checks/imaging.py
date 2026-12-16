"""Decode an image and the shared pixel helpers the checks use."""

from __future__ import annotations

import io

import numpy as np
from PIL import Image, UnidentifiedImageError

from shotwright.schemas import CheckResult

# Refuse anything larger before decoding: a defence against decompression bombs.
MAX_PIXELS = 8192 * 8192


def decode(data: bytes) -> tuple[np.ndarray | None, CheckResult]:
    """Decode `data` fully to an RGB array (H x W x 3, uint8) and report the `decode` check.

    Transparent images are composited on white, as they would be shown in a catalog.
    """
    try:
        with Image.open(io.BytesIO(data)) as probe:
            probe.verify()  # structure and checksums
        with Image.open(io.BytesIO(data)) as image:
            if image.width * image.height > MAX_PIXELS:
                raise ValueError(f"{image.width}x{image.height} is too large")
            rgb = _to_rgb(image)  # decodes every pixel: catches truncated data
            kind = image.format
    except UnidentifiedImageError:
        return None, CheckResult(name="decode", passed=False, detail="not a recognised image")
    except (OSError, SyntaxError, ValueError) as exc:
        return None, CheckResult(name="decode", passed=False, detail=f"cannot decode: {exc}")
    return np.asarray(rgb, dtype=np.uint8), CheckResult(
        name="decode", passed=True, detail=kind or ""
    )


def _to_rgb(image: Image.Image) -> Image.Image:
    if image.mode in ("RGBA", "LA", "PA") or "transparency" in image.info:
        rgba = image.convert("RGBA")
        canvas = Image.new("RGB", rgba.size, (255, 255, 255))
        canvas.paste(rgba, mask=rgba.getchannel("A"))
        return canvas
    return image.convert("RGB")


def check_size(pixels: np.ndarray, size: int) -> CheckResult:
    """The image is square and exactly `size` x `size`."""
    height, width = pixels.shape[:2]
    if width == height == size:
        return CheckResult(name="size", passed=True, detail=f"{width}x{height}")
    shape = "not square" if width != height else "wrong size"
    return CheckResult(
        name="size", passed=False, detail=f"{width}x{height}, {shape}; expected {size}x{size}"
    )


def luminance(pixels: np.ndarray) -> np.ndarray:
    """Rec. 709 luminance (0-255) of an RGB array."""
    rgb = pixels.astype(np.float32)
    return 0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1] + 0.0722 * rgb[..., 2]


def channel_distance(pixels: np.ndarray, colour: tuple[int, int, int]) -> np.ndarray:
    """Per pixel, the largest absolute channel difference from `colour` (0-255)."""
    return np.abs(pixels.astype(np.int16) - np.array(colour, dtype=np.int16)).max(axis=-1)


def border_mask(shape: tuple[int, ...], fraction: float) -> np.ndarray:
    """True in the outer band (`fraction` of the side) on all four sides."""
    height, width = shape[:2]
    band = max(1, round(min(height, width) * fraction))
    mask = np.zeros((height, width), dtype=bool)
    mask[:band, :] = mask[-band:, :] = True
    mask[:, :band] = mask[:, -band:] = True
    return mask


def border_pixels(
    pixels: np.ndarray, fraction: float, exclude: np.ndarray | None = None
) -> np.ndarray:
    """Pixels in the outer band, as N x 3, leaving out any where `exclude` is True."""
    mask = border_mask(pixels.shape, fraction)
    if exclude is not None:
        mask &= ~exclude
    return pixels[mask]


def corner_patches(
    pixels: np.ndarray, fraction: float, exclude: np.ndarray | None = None
) -> list[np.ndarray]:
    """The four corner squares (`fraction` of the side), each as N x 3, minus `exclude`."""
    height, width = pixels.shape[:2]
    side = max(1, round(min(height, width) * fraction))
    keep = ~exclude if exclude is not None else np.ones((height, width), dtype=bool)
    slices = [
        (slice(None, side), slice(None, side)),
        (slice(None, side), slice(-side, None)),
        (slice(-side, None), slice(None, side)),
        (slice(-side, None), slice(-side, None)),
    ]
    return [pixels[rows, cols][keep[rows, cols]] for rows, cols in slices]
