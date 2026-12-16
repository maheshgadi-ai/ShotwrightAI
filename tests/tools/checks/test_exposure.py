"""The exposure check."""

from __future__ import annotations

import numpy as np
from imgs import canvas, gradient_box

from shotwright.schemas import CheckSettings
from shotwright.tools.checks import check_exposure, find_subject

S = CheckSettings()


def _check(img: np.ndarray):
    return check_exposure(img, find_subject(img, S), S)


def test_well_exposed_subject_passes() -> None:
    assert _check(gradient_box(canvas(400), 60, 60, 340, 340)).passed


def test_vivid_red_is_not_dark() -> None:
    assert _check(gradient_box(canvas(400), 60, 60, 340, 340, colour=(190, 10, 20))).passed


def test_dark_subject_fails() -> None:
    result = _check(gradient_box(canvas(400), 60, 60, 340, 340, colour=(40, 30, 30)))
    assert not result.passed and "too dark" in result.detail


def test_flat_subject_fails() -> None:
    img = canvas(400)
    img[60:340, 60:340] = (120, 90, 60)
    result = _check(img)
    assert not result.passed and "flat or muddy" in result.detail


def test_blown_out_subject_fails() -> None:
    img = gradient_box(canvas(400), 60, 60, 340, 340, colour=(250, 200, 20))
    img[60:340, 60:340, 0] = 255  # red channel clipped everywhere
    result = _check(img)
    assert not result.passed and "blown out" in result.detail


def test_nothing_to_measure_is_not_applicable() -> None:
    result = _check(canvas(400))
    assert result.passed and not result.applicable
