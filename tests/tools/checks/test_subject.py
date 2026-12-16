"""Subject detection, margins and fill."""

from __future__ import annotations

import numpy as np
from imgs import canvas, gradient_box

from shotwright.schemas import CheckSettings
from shotwright.tools.checks import check_fill, check_margin, find_subject

S = CheckSettings()


def test_centred_subject_passes() -> None:
    subject = find_subject(gradient_box(canvas(400), 60, 60, 340, 340), S)
    assert subject.bbox == (60, 60, 340, 340)
    assert check_margin(subject, S).passed
    fill = check_fill(subject, S)
    assert fill.passed and "spans 70%" in fill.detail


def test_touching_an_edge_fails() -> None:
    subject = find_subject(gradient_box(canvas(400), 60, 0, 340, 280), S)
    result = check_margin(subject, S)
    assert not result.passed and "touches the left edge" in result.detail


def test_too_close_fails() -> None:
    subject = find_subject(gradient_box(canvas(400), 60, 60, 340, 392), S)  # right 2%
    result = check_margin(subject, S)
    assert not result.passed and "right 2.0%" in result.detail


def test_fill_bounds_use_the_longer_side() -> None:
    small = find_subject(gradient_box(canvas(400), 150, 150, 250, 250), S)
    assert "too small" in check_fill(small, S).detail
    large = find_subject(gradient_box(canvas(400), 10, 10, 390, 390), S)
    assert "too large" in check_fill(large, S).detail
    wide = find_subject(gradient_box(canvas(400), 170, 40, 230, 360), S)  # 80% x 15%
    assert check_fill(wide, S).passed


def test_no_subject_fails_margin_and_fill() -> None:
    subject = find_subject(canvas(400), S)
    assert not subject.found
    assert check_margin(subject, S).detail == "no subject found"
    assert not check_fill(subject, S).passed


def test_isolated_specks_are_ignored() -> None:
    img = gradient_box(canvas(400), 100, 100, 300, 300)
    rng = np.random.default_rng(1)
    for y, x in rng.integers(0, 400, size=(40, 2)):
        img[y, x] = 0  # dust
    assert find_subject(img, S).bbox == (100, 100, 300, 300)


def test_soft_shadow_is_not_subject() -> None:
    img = gradient_box(canvas(400), 60, 60, 300, 340)
    img[300:330, 40:360] = 232  # a gentle shadow, darker than white by 23
    assert find_subject(img, S).bbox == (60, 60, 300, 340)


def test_segmentation_follows_the_actual_background() -> None:
    img = gradient_box(canvas(400, (190, 190, 190)), 60, 60, 340, 340, colour=(40, 120, 220))
    assert find_subject(img, S).bbox == (60, 60, 340, 340)
