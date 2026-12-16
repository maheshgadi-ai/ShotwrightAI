"""Whitening the background on export: the border becomes 255; subject and shadow don't change."""

from __future__ import annotations

import hashlib
import io
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw

from fakes import stub_components
from shotwright.config import Settings
from shotwright.evals import render_good
from shotwright.orchestrator.batch import BatchRunner
from shotwright.orchestrator.session import create_run
from shotwright.schemas import CheckSettings, JobConfig
from shotwright.tools import RunStore, load_job, read_prompt_csv, select_rows
from shotwright.tools.checks import find_subject
from shotwright.tools.checks.imaging import border_pixels
from shotwright.tools.export import export_run
from shotwright.tools.whiten import WHITEN_RANGE, tone_curve, whiten_pixels

CHECKS = CheckSettings()
EXAMPLE = Path(__file__).resolve().parents[2] / "examples" / "grocery-sample" / "job.yaml"


def off_white(seed: int = 0, factor: float = 0.97) -> np.ndarray:
    """A synthetic photo whose white background came out grey-ish (about 247), as models do."""
    pixels = np.asarray(render_good(seed).image.convert("RGB")).astype(np.float32)
    return np.clip(np.round(pixels * factor), 0, 255).astype(np.uint8)


def assert_white_border(pixels: np.ndarray) -> None:
    """The border is pure white, bar a few pixels of grain or shadow tail darker than the
    white point (the border's 1st percentile), which end up just short of it."""
    border = border_pixels(pixels, 0.02)
    assert (border == 255).all(axis=-1).mean() >= 0.999
    assert border.min() >= 250


def shadow_band(pixels: np.ndarray, source: np.ndarray) -> np.ndarray:
    """The strip just under the subject (as found in `source`), where its shadow falls."""
    _top, left, bottom, right = find_subject(source, CHECKS).bbox
    return pixels[bottom : bottom + 40, left:right]


@pytest.mark.parametrize("background", [240, 247, 250, 253, 254])
def test_the_tone_curve_is_smooth_identity_below_the_knee_and_white_at_the_background(
    background: int,
) -> None:
    curve = tone_curve(background).astype(int)
    knee = background - WHITEN_RANGE
    assert (curve[: knee + 1] == np.arange(knee + 1)).all()  # the shadow's body is untouched
    assert (curve[background:] == 255).all()
    steps = np.diff(curve)
    assert (steps >= 0).all()  # monotone: no tone reversal
    assert steps.max() <= 3  # no hard clip: no jump anywhere
    assert (curve[knee + 1 : background] < 255).sum() >= WHITEN_RANGE // 2  # eases in


def test_pure_white_needs_no_curve() -> None:
    assert (tone_curve(255) == np.arange(256)).all()


@pytest.mark.parametrize("seed", range(3))
def test_the_border_becomes_white_and_the_subject_and_shadow_do_not_change(seed: int) -> None:
    source = off_white(seed)
    assert np.median(border_pixels(source, 0.02)) < 250
    out = whiten_pixels(source, CHECKS)
    assert_white_border(out)
    subject = find_subject(source, CHECKS)
    assert (out[subject.mask] == source[subject.mask]).all()
    before, after = shadow_band(source, source), shadow_band(out, source)
    assert after.min() == before.min()  # the darkest shadow keeps its depth
    body = before.max(axis=-1) <= int(np.median(border_pixels(source, 0.02))) - WHITEN_RANGE
    assert body.any() and (after[body] == before[body]).all()  # the shadow's body is intact


def test_bright_parts_inside_an_item_are_never_lifted() -> None:
    """Clear glass or white milk can be as bright as the background: the outline protects it."""
    pixels = np.full((1024, 1024, 3), 247, dtype=np.uint8)
    image = Image.fromarray(pixels)
    draw = ImageDraw.Draw(image)
    draw.rounded_rectangle((380, 200, 640, 820), radius=60, outline=(120, 120, 120), width=6)
    draw.rectangle((430, 300, 590, 760), fill=(249, 249, 248))  # milk, brighter than the bg
    # A gap in the glass outline, as a clear-glass edge leaves.
    draw.rectangle((377, 450, 390, 520), fill=(247, 247, 247))
    source = np.asarray(image)
    out = whiten_pixels(source, CHECKS)
    assert (out[300:760, 430:590] == source[300:760, 430:590]).all()
    assert (out[:100] == 255).all()


def test_a_grey_background_the_prompt_asked_for_is_left_alone() -> None:
    source = off_white(0, factor=0.8)  # background about 204
    assert (whiten_pixels(source, CHECKS) == source).all()


def test_off_by_default_and_on_in_the_example_job() -> None:
    minimal = {"name": "j", "csv": "p.csv", "references": {"products": "r.jpg"}}
    assert JobConfig.model_validate(minimal).output.whiten_background is False
    assert load_job(EXAMPLE).output.whiten_background is True


# ---- export ---------------------------------------------------------------------------


@pytest.fixture
def approved(make_job, tmp_path: Path):
    """A run with one approved row whose stored image has an off-white background."""

    def build(whiten: bool) -> RunStore:
        csv = 'no,folder,file_name,prompt\n1,products,a.png,"Apples on a pure white background."\n'
        extra = f"output:\n  whiten_background: {str(whiten).lower()}\n"
        job = load_job(make_job(csv, references={"products": "ref.png"}, extra_yaml=extra))
        parsed, _ = read_prompt_csv(job.csv, job.columns)
        root = tmp_path / f"out-{whiten}"
        store = create_run(
            job,
            parsed,
            select_rows(parsed.rows),
            output_root=root,
            profile="budget",
            settings=Settings(_env_file=None),
        )
        BatchRunner(store, stub_components(), cache_dir=root / ".cards").run()
        store = RunStore.load(store.run_dir)
        attempt = store.state.row(1).chosen
        buffer = io.BytesIO()
        Image.fromarray(off_white()).save(buffer, "PNG")
        (store.run_dir / attempt.image_file).write_bytes(buffer.getvalue())
        store.set_row_status(1, "approved")
        return store

    return build


def exported(store: RunStore) -> tuple[np.ndarray, str]:
    stored = store.run_dir / str(store.state.row(1).chosen.image_file)
    digest = hashlib.sha256(stored.read_bytes()).hexdigest()
    result = export_run(store.run_dir, store.state, store.job(), make_zip=False)
    after = hashlib.sha256(stored.read_bytes()).hexdigest()
    assert after == digest  # the stored attempt is never changed
    return np.asarray(Image.open(result.written[0]).convert("RGB")), digest


def test_export_whitens_only_the_exported_file(approved) -> None:
    pixels, _ = exported(approved(True))
    assert_white_border(pixels)
    source = off_white()
    subject = find_subject(source, CHECKS)
    assert (pixels[subject.mask] == source[subject.mask]).all()


def test_export_without_whitening_keeps_the_background(approved) -> None:
    pixels, _ = exported(approved(False))
    assert (pixels == off_white()).all()
