"""Image formats: the extension for paid-for image bytes, and writing an approved image in
the format its file name (or the job) asks for."""

from __future__ import annotations

import io
from pathlib import Path

from PIL import Image

from shotwright.schemas import EXTENSION_FORMATS, ImageFormat, OutputSettings

PIL_FORMATS: dict[ImageFormat, str] = {"jpeg": "JPEG", "png": "PNG", "webp": "WEBP"}


def output_format(file_name: str, settings: OutputSettings) -> ImageFormat:
    if settings.format != "auto":
        return settings.format
    return EXTENSION_FORMATS[Path(file_name).suffix.lower()]


def encode(data: bytes, fmt: ImageFormat, quality: int) -> bytes:
    """Re-encode image bytes. JPEG has no transparency, so it is flattened onto white."""
    with Image.open(io.BytesIO(data)) as image:
        image.load()
        if fmt == "jpeg" and image.mode != "RGB":
            rgba = image.convert("RGBA")
            flat = Image.new("RGB", rgba.size, (255, 255, 255))
            flat.paste(rgba, mask=rgba.getchannel("A"))
            image = flat
        out = io.BytesIO()
        options: dict[str, object] = {}
        if fmt in ("jpeg", "webp"):
            options["quality"] = quality
        if fmt == "jpeg":
            options["optimize"] = True
        image.save(out, PIL_FORMATS[fmt], **options)
        return out.getvalue()


def image_extension(data: bytes) -> str:
    """The file extension for image bytes, from their signature."""
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return "png"
    if data.startswith(b"\xff\xd8\xff"):
        return "jpg"
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "webp"
    return "bin"  # saved as paid for; the decode check then fails it
