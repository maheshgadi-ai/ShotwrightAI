"""Decoding and the size check."""

from __future__ import annotations

import io

import numpy as np
import pytest
from imgs import canvas, gradient_box, to_png
from PIL import Image

from shotwright.tools.checks import check_size, decode, imaging, run_checks


@pytest.mark.parametrize("fmt", ["PNG", "JPEG", "WEBP"])
def test_decodes_common_formats(fmt: str) -> None:
    buf = io.BytesIO()
    Image.new("RGB", (32, 32), (10, 20, 30)).save(buf, fmt)
    pixels, result = decode(buf.getvalue())
    assert result.passed and result.detail == fmt
    assert pixels.shape == (32, 32, 3)


@pytest.mark.parametrize(
    "data",
    [b"", b"not an image", b"truncated-PNG", b"truncated-JPEG"],
    ids=["empty", "garbage", "truncated-png", "truncated-jpeg"],
)
def test_undecodable_images_fail(data: bytes) -> None:
    if data.startswith(b"truncated-"):  # a real image with its last half missing
        noisy = np.random.default_rng(0).integers(0, 255, (64, 64, 3), dtype=np.uint8)
        fmt = data.decode().split("-")[1]
        buf = io.BytesIO()
        Image.fromarray(noisy).save(buf, fmt)
        full = buf.getvalue()
        data = full[: len(full) // 2]
    pixels, result = decode(data)
    assert pixels is None and not result.passed
    assert run_checks(data, prompt="", size=64) == [result]


def test_transparency_is_composited_on_white() -> None:
    buf = io.BytesIO()
    Image.new("RGBA", (8, 8), (255, 0, 0, 0)).save(buf, "PNG")
    pixels, _ = decode(buf.getvalue())
    assert (pixels == 255).all()


def test_oversized_images_are_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(imaging, "MAX_PIXELS", 100)
    _, result = decode(to_png(canvas(64)))
    assert not result.passed and "too large" in result.detail


def test_size_check() -> None:
    assert check_size(canvas(64), 64).passed
    wrong = check_size(canvas(32), 64)
    assert not wrong.passed and "wrong size" in wrong.detail
    tall = np.zeros((64, 32, 3), dtype=np.uint8)
    assert "not square" in check_size(tall, 64).detail


def test_run_checks_reports_every_check_in_order() -> None:
    img = gradient_box(canvas(400), 60, 60, 340, 340)
    results = run_checks(to_png(img), prompt="on a pure white background", size=400)
    assert [r.name for r in results] == [
        "decode",
        "size",
        "background",
        "margin",
        "fill",
        "text",
        "exposure",
    ]
    assert all(r.passed for r in results), [(r.name, r.detail) for r in results]
