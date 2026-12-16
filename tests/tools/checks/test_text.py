"""The text check: fail on strong text, suspects for weak hits, noise ignored; real OCR."""

from __future__ import annotations

import socket

import numpy as np
import pytest
from imgs import canvas, gradient_box
from PIL import Image, ImageDraw, ImageFont

from shotwright.schemas import CheckSettings
from shotwright.tools.checks import (
    RapidOcrDetector,
    TextHit,
    check_text,
    default_detector,
    find_subject,
)

S = CheckSettings()


def line(x: float, y: float, width: float, height: float, skew: float = 0.0) -> tuple:
    """A text-line box: clockwise from top-left; `skew` shortens the bottom edge."""
    return ((x, y), (x + width, y), (x + width - skew * width, y + height), (x, y + height))


SLIVER = line(10, 10, 7, 22)  # what pear speckles read as: a few pixels across


class FakeDetector:
    def __init__(self, *hits: TextHit) -> None:
        self.hits = list(hits)
        self.shapes: list[tuple[int, ...]] = []

    def detect(self, pixels: np.ndarray) -> list[TextHit]:
        self.shapes.append(pixels.shape)
        return list(self.hits)


def test_clean_image_passes() -> None:
    assert check_text(canvas(64), FakeDetector(), S).passed


def test_confident_text_fails() -> None:
    hit = TextHit("NET WT 500g", 0.98, line(10, 10, 300, 40))
    result = check_text(canvas(64), FakeDetector(hit), S)
    assert not result.passed and "'NET WT 500g' (0.98)" in result.detail
    assert result.suspects == []


@pytest.mark.parametrize(
    "hit",
    [
        TextHit("01212", 0.68, line(10, 10, 120, 30)),  # pear speckles, as reported
        TextHit("2P", 0.67, line(10, 10, 40, 30)),  # walnut ridges
        TextHit("The", 0.84, line(10, 10, 60, 30)),  # walnut ridges: below 0.9
        TextHit("THUES", 0.95, SLIVER),  # confident, but a sliver, not a line of print
        TextHit("A1", 0.95, line(10, 10, 40, 30)),  # only two characters
        TextHit("FRESH", 0.95, line(10, 10, 400, 30, skew=0.5)),  # not a straight line
        TextHit("WE", 0.95, line(10, 10, 900, 300)),  # one box over a whole item
    ],
    ids=["speckles", "ridges", "below-0.9", "sliver", "two-chars", "skewed", "too-wide"],
)
def test_weak_hits_are_suspects_not_failures(hit: TextHit) -> None:
    result = check_text(canvas(64), FakeDetector(hit), S)
    assert result.passed
    (suspect,) = result.suspects
    assert (suspect.id, suspect.text, suspect.ruling) == (1, hit.text, None)
    assert "for the inspector" in result.detail


def test_suspect_boxes_are_given_in_image_pixels() -> None:
    hit = TextHit("01212", 0.68, ((10.4, 20), (130, 20), (130, 50.6), (10.4, 50.6)))
    (suspect,) = check_text(canvas(64), FakeDetector(hit), S).suspects
    assert suspect.box == (10, 20, 130, 51)


def test_suspects_are_capped_strongest_first() -> None:
    hits = [TextHit(f"K{i}", 0.5 + i / 100, SLIVER) for i in range(10)]
    suspects = check_text(canvas(64), FakeDetector(*hits), S).suspects
    assert [s.text for s in suspects] == ["K9", "K8", "K7", "K6", "K5", "K4"]
    assert [s.id for s in suspects] == [1, 2, 3, 4, 5, 6]


def test_a_strong_hit_fails_even_beside_suspects() -> None:
    hits = [TextHit("2P", 0.67, SLIVER), TextHit("500g", 0.97, line(0, 0, 120, 40))]
    result = check_text(canvas(64), FakeDetector(*hits), S)
    assert not result.passed and "'500g'" in result.detail


@pytest.mark.parametrize(
    "hit",
    [
        TextHit("SALE", 0.4),
        TextHit("●", 0.9),
        TextHit("O", 0.95),
        TextHit("—·", 0.99),
        TextHit("00", 0.95),
        TextHit("9O", 0.9),
        TextHit("Co", 0.7),
    ],
    ids=["low-confidence", "symbol", "single-char", "punctuation", "00", "9O", "Co"],
)
def test_noise_hits_are_ignored(hit: TextHit) -> None:
    result = check_text(canvas(64), FakeDetector(hit), S)
    assert result.passed and result.suspects == []


@pytest.mark.parametrize("text", ["500g", "B12", "COOL"])
def test_round_glyph_rule_keeps_real_print(text: str) -> None:
    hit = TextHit(text, 0.95, line(0, 0, 40 * len(text), 40))
    assert not check_text(canvas(64), FakeDetector(hit), S).passed


def test_round_glyph_rule_keeps_short_codes_as_suspects() -> None:
    assert check_text(canvas(64), FakeDetector(TextHit("A1", 0.9)), S).suspects


def test_second_pass_reads_the_enlarged_subject() -> None:
    img = gradient_box(canvas(1024), 300, 350, 700, 650)  # 400 x 300 subject
    detector = FakeDetector()
    check_text(img, detector, S, find_subject(img, S))
    assert detector.shapes[0] == (1024, 1024, 3)
    assert max(detector.shapes[1][:2]) == 1280  # the crop, enlarged
    detector = FakeDetector()
    check_text(img, detector, CheckSettings(ocr_zoom_side=0), find_subject(img, S))
    assert len(detector.shapes) == 1


def test_thresholds_are_configurable() -> None:
    strict = CheckSettings(ocr_fail_chars=1, ocr_fail_confidence=0.3, ocr_suspect_confidence=0.3)
    assert not check_text(canvas(64), FakeDetector(TextHit("X", 0.4)), strict).passed
    with pytest.raises(ValueError, match="must not exceed"):
        CheckSettings(ocr_suspect_confidence=0.95, ocr_fail_confidence=0.9)


def test_zoomed_hits_are_judged_at_their_own_scale_and_mapped_back() -> None:
    img = gradient_box(canvas(1024), 300, 350, 700, 650)  # 400 x 300 subject

    class ZoomOnly(FakeDetector):
        def detect(self, pixels: np.ndarray) -> list[TextHit]:
            self.shapes.append(pixels.shape)
            # 32 px tall in the 1280-px crop: a line of print there, though only ~10 px
            # tall once mapped back into the full image.
            return (
                [TextHit("FRESH", 0.97, line(320, 320, 150, 32))] if len(self.shapes) == 2 else []
            )

    result = check_text(img, ZoomOnly(), S, find_subject(img, S))
    assert not result.passed  # judged in the crop's pixels, where it is a clear line


def test_long_lists_are_summarised() -> None:
    hits = [TextHit(f"AB{i}", 0.95, line(0, 0, 120, 40)) for i in range(5)]
    assert "and 2 more" in check_text(canvas(64), FakeDetector(*hits), S).detail


def _with_text(text: str) -> np.ndarray:
    img = Image.fromarray(gradient_box(canvas(600), 80, 80, 520, 520))
    draw = ImageDraw.Draw(img)
    draw.rectangle((150, 260, 450, 340), fill=(245, 245, 235))
    draw.text((170, 275), text, fill=(20, 20, 20), font=ImageFont.load_default(size=40))
    return np.asarray(img)


def test_real_ocr_finds_printed_text() -> None:
    result = check_text(_with_text("NET WT 500g"), default_detector(), S)
    assert not result.passed and "500" in result.detail


def test_real_ocr_passes_a_clean_subject() -> None:
    assert check_text(gradient_box(canvas(600), 80, 80, 520, 520), default_detector(), S).passed


def test_ocr_runs_without_network(monkeypatch: pytest.MonkeyPatch) -> None:
    def refuse(*args, **kwargs):
        raise AssertionError("OCR tried to use the network")

    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(socket, "create_connection", refuse)
    hits = RapidOcrDetector().detect(_with_text("FRESH 1kg"))  # a fresh engine: loads models
    assert any("1kg" in h.text.replace(" ", "") for h in hits)
