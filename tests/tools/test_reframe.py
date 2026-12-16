"""Reframing: an intact, too-large image is shrunk and re-centred; anything else is refused."""

from __future__ import annotations

import io

import numpy as np
import pytest
from PIL import Image, ImageDraw

from fakes import NoText
from shotwright.evals import DEFECTS, plant, render_good
from shotwright.schemas import CheckSettings, ReframeSettings
from shotwright.tools.checks import decode, find_subject, passed, run_checks
from shotwright.tools.checks.subject import fill_fraction, margins
from shotwright.tools.reframe import reframe_image

CHECKS = CheckSettings()
SEEDS = range(4)


def png(image: Image.Image) -> bytes:
    buffer = io.BytesIO()
    image.save(buffer, "PNG")
    return buffer.getvalue()


def checked(image: Image.Image, prompt: str) -> tuple[bytes, list]:
    data = png(image)
    return data, run_checks(data, prompt=prompt, size=1024, detector=NoText())


def planted(defect: str, seed: int = 0) -> tuple[bytes, list, str]:
    good = render_good(seed)
    data, results = checked(plant(good.image, defect, seed=seed), good.prompt)
    return data, results, good.prompt


def pixels(data: bytes) -> np.ndarray:
    decoded, _ = decode(data)
    assert decoded is not None
    return decoded


@pytest.mark.parametrize("seed", SEEDS)
def test_too_large_but_intact_is_reframed_and_then_passes_every_code_check(seed: int) -> None:
    data, before, prompt = planted("too_large_intact", seed)
    assert {r.name for r in before if not r.passed} >= {"fill"}
    outcome = reframe_image(data, before, CHECKS, ReframeSettings())
    assert outcome.plan.ok, outcome.plan.reason
    assert outcome.data is not None
    after = run_checks(outcome.data, prompt=prompt, size=1024, detector=NoText())
    assert passed(after), [(r.name, r.detail) for r in after if not r.passed]
    subject = find_subject(pixels(outcome.data), CHECKS)
    assert fill_fraction(subject) == pytest.approx(0.70, abs=0.01)
    found = margins(subject)  # centred: equal space on opposite sides
    assert found["left"] == pytest.approx(found["right"], abs=0.01)
    assert found["top"] == pytest.approx(found["bottom"], abs=0.01)
    assert outcome.plan.scale == pytest.approx(0.70 / outcome.plan.fill_before)


@pytest.mark.parametrize("seed", SEEDS)
def test_an_item_cut_off_at_the_edge_is_not_reframed(seed: int) -> None:
    data, before, _ = planted("crop", seed)
    outcome = reframe_image(data, before, CHECKS, ReframeSettings())
    assert not outcome.plan.ok and outcome.data is None
    assert "edge" in outcome.plan.reason


@pytest.mark.parametrize("defect", ["grey_background", "linen_background", "too_small", "text"])
def test_other_faults_are_never_reframed(defect: str) -> None:
    good = render_good(0)
    image = plant(good.image, defect, seed=0)
    data = png(image)
    # A real text detector isn't needed: plant the result the text check would give.
    results = run_checks(data, prompt=good.prompt, size=1024, detector=NoText())
    if defect == "text":
        results = [r.model_copy(update={"passed": r.name != "text"}) for r in results]
    outcome = reframe_image(data, results, CHECKS, ReframeSettings())
    assert not outcome.plan.ok and outcome.data is None


def test_a_planted_defect_marked_reframable_exists() -> None:
    assert [n for n, d in DEFECTS.items() if d.reframable] == ["too_large_intact"]


def test_a_failure_found_by_the_inspector_is_never_reframed() -> None:
    data, before, _ = planted("too_large_intact")
    inspector = before[0].model_copy(
        update={"name": "margin", "source": "inspector", "passed": False}
    )
    outcome = reframe_image(data, [*before, inspector], CHECKS, ReframeSettings())
    assert not outcome.plan.ok


def test_a_passing_image_needs_no_reframing() -> None:
    good = render_good(0)
    data, results = checked(good.image, good.prompt)
    assert passed(results)
    assert not reframe_image(data, results, CHECKS, ReframeSettings()).plan.ok


def test_a_thin_part_reaching_the_edge_is_refused_even_outside_the_box() -> None:
    """A stem a few pixels wide is too thin for the bounding box, but it is still cut off."""
    good = render_good(1)
    image = plant(good.image, "too_large_intact", seed=1)
    subject = find_subject(np.asarray(image), CHECKS)
    assert subject.bbox is not None
    top, _left, bottom, right = subject.bbox
    cy = (top + bottom) // 2
    ImageDraw.Draw(image).line([(right - 5, cy), (1023, cy)], fill=(40, 120, 40), width=3)
    data, results = checked(image, good.prompt)
    thin = find_subject(pixels(data), CHECKS)
    assert thin.bbox is not None and thin.bbox[3] < 1024  # the box ignores the stem
    outcome = reframe_image(data, results, CHECKS, ReframeSettings())
    assert not outcome.plan.ok and "right edge" in outcome.plan.reason


def test_a_textured_border_is_refused() -> None:
    data, before, _ = planted("too_large_intact")
    source = pixels(data)
    subject = find_subject(source, CHECKS)
    stripes = (np.arange(1024) // 4 % 2 * 26).astype(np.int16)  # 26 < subject threshold 32
    woven = source.astype(np.int16) - stripes[None, :, None]
    textured = np.where(subject.mask[..., None], source, np.clip(woven, 0, 255))
    image = Image.fromarray(textured.astype(np.uint8))
    data2 = png(image)
    # Same code-check verdicts as before (the background check is given as passed).
    outcome = reframe_image(data2, before, CHECKS, ReframeSettings())
    assert not outcome.plan.ok and "border" in outcome.plan.reason


def test_a_tiny_result_is_refused() -> None:
    data, before, _ = planted("too_large_intact")
    outcome = reframe_image(data, before, CHECKS, ReframeSettings(min_subject_px=800))
    assert not outcome.plan.ok and "800 px" in outcome.plan.reason


def test_disabled_reframing_still_plans_but_changes_nothing() -> None:
    data, before, _ = planted("too_large_intact")
    outcome = reframe_image(data, before, CHECKS, ReframeSettings(enabled=False))
    assert outcome.plan.ok and outcome.data is None


def test_an_off_centre_item_of_the_right_size_is_only_moved() -> None:
    good = render_good(2)
    source = np.asarray(good.image)
    subject = find_subject(source, CHECKS)
    shift = round(subject.bbox[1] - 0.02 * 1024)  # 2% from the left edge
    moved = np.roll(source, -shift, axis=1)
    data, results = checked(Image.fromarray(moved), good.prompt)
    assert {r.name for r in results if not r.passed} == {"margin"}
    outcome = reframe_image(data, results, CHECKS, ReframeSettings())
    assert outcome.plan.ok and outcome.plan.scale == 1.0
    after = run_checks(outcome.data, prompt=good.prompt, size=1024, detector=NoText())
    assert passed(after)


def test_the_shadow_survives_and_no_seam_shows_on_a_grainy_background() -> None:
    data, before, prompt = planted("too_large_intact", 3)
    grain = pixels(data).astype(np.int16)  # real backgrounds carry a level or two of grain
    rng = np.random.default_rng(1)
    grain += rng.integers(-2, 3, grain.shape[:2], dtype=np.int16)[..., None]
    source = np.clip(grain, 0, 255).astype(np.uint8)
    data = png(Image.fromarray(source))
    outcome = reframe_image(data, before, CHECKS, ReframeSettings())
    assert outcome.data is not None
    out = pixels(outcome.data).astype(np.int16)

    # Shadow: the darkest background-ish pixel under the subject keeps its depth.
    def shadow_depth(img: np.ndarray) -> int:
        s = find_subject(img.astype(np.uint8), CHECKS)
        _top, left, bottom, right = s.bbox
        below = img[bottom : bottom + 40, left:right].mean(axis=-1)
        return int(255 - below.min())

    assert shadow_depth(out) >= shadow_depth(source.astype(np.int16)) - 4
    # Seam: no step across the pasted edge larger than the grain itself.
    side = round(1024 * outcome.plan.scale)
    s0 = find_subject(source, CHECKS)
    left = round(512 - (s0.bbox[1] + s0.bbox[3]) / 2 * side / 1024)
    rows = slice(300, 700)
    step = np.abs(out[rows, left] - out[rows, left - 1]).max()
    assert step <= 6
    after = run_checks(outcome.data, prompt=prompt, size=1024, detector=NoText())
    assert passed(after)


def test_a_too_small_item_is_refused_even_when_its_size_would_be_allowed() -> None:
    data, results, _ = planted("too_small")
    outcome = reframe_image(data, results, CHECKS, ReframeSettings(min_subject_px=16))
    assert not outcome.plan.ok and "too small" in outcome.plan.reason


def test_no_seam_where_the_background_shades_gently() -> None:
    """Real backgrounds shade a few levels across the frame. Pasted flat onto a canvas of
    the median colour, that would leave a visible step at the paste edge; feathered, the
    step is spread over several pixels."""
    data, before, prompt = planted("too_large_intact", 0)
    source = pixels(data).astype(np.int16)
    subject = find_subject(source.astype(np.uint8), CHECKS)
    shade = np.linspace(-9, 0, 1024).round().astype(np.int16)  # 246 at the left, 255 right
    shaded = np.where(subject.mask[..., None], source, source + shade[None, :, None])
    data = png(Image.fromarray(np.clip(shaded, 0, 255).astype(np.uint8)))
    outcome = reframe_image(data, before, CHECKS, ReframeSettings())
    assert outcome.data is not None
    out = pixels(outcome.data).astype(np.int16)
    s0 = find_subject(np.clip(shaded, 0, 255).astype(np.uint8), CHECKS)
    factor = round(1024 * outcome.plan.scale) / 1024
    left = round(512 - (s0.bbox[1] + s0.bbox[3]) / 2 * factor)
    top = round(512 - (s0.bbox[0] + s0.bbox[2]) / 2 * factor)
    # Across the pasted left edge, near its top corner (background only).
    band = out[max(0, top - 12) : top + 12, left - 12 : left + 40]
    assert np.abs(np.diff(band, axis=1)).max() <= 1
    assert passed(run_checks(outcome.data, prompt=prompt, size=1024, detector=NoText()))
