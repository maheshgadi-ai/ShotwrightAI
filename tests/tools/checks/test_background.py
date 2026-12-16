"""The background check and reading the expected colour from the prompt."""

from __future__ import annotations

import numpy as np
import pytest
from imgs import canvas, gradient_box

from shotwright.schemas import CheckSettings
from shotwright.tools.checks import check_background, expected_background, find_subject

S = CheckSettings()


@pytest.mark.parametrize(
    ("prompt", "expected"),
    [
        ("Apples on a pure white background.", "white"),
        ("Bread, white seamless backdrop, soft light", "white"),
        ("Mugs on a plain white studio background", "white"),
        ("on a light gray background", "light_grey"),
        ("on a Light Grey background", "light_grey"),
        ("on a grey background", "grey"),
        ("Dramatic shot on a black background", "black"),
        ("on an off-white background", None),
        ("A white plate on a wooden table", None),
        ("No background mentioned", None),
    ],
)
def test_background_from_prompt(prompt: str, expected: str | None) -> None:
    spec = expected_background(prompt)
    assert (spec.name if spec else None) == expected


def test_setting_overrides_the_prompt() -> None:
    assert expected_background("on a black background", "white").name == "white"
    assert expected_background("on a white background", "none") is None


def _white() -> np.ndarray:
    return gradient_box(canvas(400), 80, 80, 320, 320)


def test_clean_white_passes() -> None:
    assert check_background(_white(), expected_background("white background"), S).passed


def test_grey_tint_fails() -> None:
    img = _white()
    img[img.sum(axis=-1) == 765] = 205
    result = check_background(img, expected_background("white background"), S)
    assert not result.passed and "of the border is white" in result.detail


def test_texture_fails_even_when_every_pixel_is_within_tolerance() -> None:
    rng = np.random.default_rng(0)
    img = canvas(400, (128, 128, 128)).astype(np.int16)
    img += rng.integers(-18, 19, size=(400, 400, 1), dtype=np.int16)  # +-18 < tolerance 20
    result = check_background(img.astype(np.uint8), expected_background("grey background"), S)
    assert not result.passed and "textured" in result.detail
    assert "of the border is" not in result.detail  # colour itself matched


def test_a_dark_corner_fails() -> None:
    img = _white()
    img[:20, :20] = 120  # e.g. a vignette or a prop in one corner
    result = check_background(img, expected_background("white background"), S)
    assert not result.passed and "top-left" in result.detail


def test_not_applicable_without_a_named_background() -> None:
    result = check_background(_white(), None, S)
    assert result.passed and not result.applicable


def test_subject_at_the_edge_is_not_a_background_failure() -> None:
    img = gradient_box(canvas(400), 0, 100, 300, 300)  # touches the top edge
    subject = find_subject(img, S)
    spec = expected_background("white background")
    assert not check_background(img, spec, S).passed  # judged naively, the border fails
    assert check_background(img, spec, S, subject.mask).passed


def test_subject_covering_the_border_fails() -> None:
    img = gradient_box(canvas(400), 0, 0, 400, 400)
    subject = find_subject(img, S)
    result = check_background(img, expected_background("white background"), S, subject.mask)
    assert not result.passed
