"""Planted defects: each one trips exactly the checks its label says, deterministically."""

from __future__ import annotations

import io
from functools import cache
from pathlib import Path

import numpy as np
import pytest

from shotwright.evals import (
    DEFECTS,
    SUBTLE_TEXT,
    build_defect_set,
    plant,
    read_labels,
    render_good,
    synthetic_sources,
)
from shotwright.schemas import CheckSettings
from shotwright.tools.checks import run_checks

SEEDS = (0, 1, 4)  # seed 4 renders on a light grey background


@cache
def _failed(seed: int, defect: str, zoom: int = 1280) -> frozenset[str]:
    good = render_good(seed)
    image = good.image if defect == "good" else plant(good.image, defect, seed=seed)
    buf = io.BytesIO()
    image.save(buf, "PNG")
    settings = CheckSettings(ocr_zoom_side=zoom)
    results = run_checks(buf.getvalue(), prompt=good.prompt, size=1024, settings=settings)
    return frozenset(r.name for r in results if not r.passed)


@pytest.mark.parametrize("seed", range(6))
def test_good_images_pass_every_check(seed: int) -> None:
    assert _failed(seed, "good") == frozenset()


@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("defect", sorted(DEFECTS))
def test_each_defect_trips_its_checks_and_no_others(defect: str, seed: int) -> None:
    spec = DEFECTS[defect]
    failed = _failed(seed, defect)
    if not spec.code_may_miss:  # subtle text is measured (see evaluation), not guaranteed
        assert spec.expected <= failed, f"missed: {sorted(spec.expected - failed)}"
    assert failed <= spec.expected | spec.allowed, f"unexpected: {sorted(failed - spec.expected)}"


def test_subtle_text_is_labelled_for_the_inspector() -> None:
    assert set(SUBTLE_TEXT) == {
        "text_small",
        "text_low_contrast",
        "text_angled",
        "text_curved",
        "text_edge_code",
    }
    for name in SUBTLE_TEXT:
        spec = DEFECTS[name]
        assert spec.expected == {"text"} and spec.inspector and spec.code_may_miss


# Print that OCR misses at full frame and reads at 0.99+ when zoomed, on arm64 and x86_64.
@pytest.mark.parametrize("seed", [2, 4, 10, 14])
def test_zoomed_ocr_pass_finds_small_print(seed: int) -> None:
    assert "text" in _failed(seed, "text_small")
    assert "text" not in _failed(seed, "text_small", zoom=0)


def test_zoomed_ocr_pass_flags_borderline_small_print() -> None:
    # The same pixels read as a strong hit on arm64 and a weak one on x86_64 (ONNX Runtime
    # kernels differ), so only "flagged at all" holds everywhere: a fail or a suspect.
    good = render_good(0)
    buf = io.BytesIO()
    plant(good.image, "text_small", seed=0).save(buf, "PNG")

    def text_check(zoom: int):
        settings = CheckSettings(ocr_zoom_side=zoom)
        results = run_checks(buf.getvalue(), prompt=good.prompt, size=1024, settings=settings)
        return next(r for r in results if r.name == "text")

    zoomed, unzoomed = text_check(1280), text_check(0)
    assert not zoomed.passed or zoomed.suspects
    assert unzoomed.passed and not unzoomed.suspects


def test_every_code_check_has_a_defect_that_proves_it() -> None:
    covered = set().union(*(d.expected for d in DEFECTS.values() if not d.code_may_miss))
    assert covered == {"background", "margin", "fill", "text", "exposure"}


def test_inspector_only_defects_are_labelled() -> None:
    inspector_only = {n for n, d in DEFECTS.items() if d.inspector and not d.expected}
    assert inspector_only == {"logo", "desaturated"}


def test_defects_are_deterministic() -> None:
    image = render_good(3).image
    for defect in DEFECTS:
        first = np.asarray(plant(image, defect, seed=7))
        assert np.array_equal(first, np.asarray(plant(image, defect, seed=7))), defect
    assert np.array_equal(np.asarray(render_good(3).image), np.asarray(image))


def test_unknown_defect_and_blank_image_are_refused() -> None:
    with pytest.raises(ValueError, match="unknown defect"):
        plant(render_good(0).image, "smudge")
    from PIL import Image

    with pytest.raises(ValueError, match="no subject"):
        plant(Image.new("RGB", (64, 64), "white"), "crop")


def test_defect_set_is_labelled_and_byte_identical(tmp_path: Path) -> None:
    sources = synthetic_sources(1, seed=2, size=256)
    labels = build_defect_set(sources, tmp_path / "a", seed=5)
    build_defect_set(sources, tmp_path / "b", seed=5)
    assert len(labels) == 1 + len(DEFECTS)
    assert labels[0].defect == "good" and not labels[0].expected_code_failures
    for label in labels:
        a = (tmp_path / "a" / label.file).read_bytes()
        assert a == (tmp_path / "b" / label.file).read_bytes(), label.file
    text = (tmp_path / "a" / "labels.csv").read_text(encoding="utf-8")
    assert text.splitlines()[0] == (
        "file,source,defect,prompt,expected_code_failures,allowed_code_failures,"
        "inspector_should_fail,code_may_miss,folder"
    )
    assert "synthetic-002__too_large.png,synthetic-002,too_large," in text
    assert ",fill;margin,background,no,no," in text
    assert "synthetic-002__text_curved.png" in text and ",text,,yes,yes," in text
    assert read_labels(tmp_path / "a") == labels
