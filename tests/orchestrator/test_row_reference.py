"""The CSV's optional per-row `reference` column, with the folder's reference as fallback."""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest
from PIL import Image

from fakes import CARD, StubGenerator, StubInspector, stub_components
from shotwright.config import Settings
from shotwright.orchestrator.batch import BatchRunner
from shotwright.orchestrator.session import create_run
from shotwright.schemas import CallCost, StyleAnalysis, StyleCard
from shotwright.tools import RunStore, load_job, read_prompt_csv, select_rows
from shotwright.tools.run_log import run_log_lines
from shotwright.tools.validation import validate_job


def csv_text(*references: str) -> str:
    rows = (
        f"{n},products,i{n}.png,Item {n} on a pure white background.,{ref}\n"
        for n, ref in enumerate(references, 1)
    )
    return "no,folder,file_name,prompt,reference\n" + "".join(rows)


class RecordingGenerator(StubGenerator):
    def __init__(self) -> None:
        super().__init__()
        self.sent: dict[str, bytes] = {}

    def generate(self, prompt: str, reference, **kwargs):
        self.sent[prompt] = Path(reference).read_bytes()
        return super().generate(prompt, reference, **kwargs)


class RecordingInspector(StubInspector):
    def __init__(self) -> None:
        super().__init__()
        self.cards: dict[str, str] = {}

    def run(self, data):
        self.cards[data.prompt] = data.style_card.summary
        return super().run(data)


class AnalystByImage:
    """A style card whose summary is the analysed image's bytes, so cards can be told apart."""

    def analyse(self, folder, image_path, cache):
        summary = Path(image_path).read_bytes().hex()
        card = StyleCard(**{**CARD, "summary": summary})
        return StyleAnalysis(card=card, cost=CallCost(cost_usd=0.02))


def test_a_row_reference_replaces_the_folder_reference(make_job, tmp_path, image_writer) -> None:
    path = make_job(
        csv_text("", "dairy/milk.png"),
        references={"products": "ref.png"},
        extra_yaml="reference_dir: photos\n",
    )
    folder_ref = (path.parent / "ref.png").read_bytes()
    milk = path.parent / "photos" / "dairy" / "milk.png"
    image_writer(milk, "PNG", size=(32, 32))
    row_ref = milk.read_bytes()
    assert row_ref != folder_ref

    job = load_job(path)
    report, _ = validate_job(job)
    assert report.ok, report.issues
    assert report.reference_count == 2
    parsed, _ = read_prompt_csv(job.csv, job.columns)
    store = create_run(
        job,
        parsed,
        select_rows(parsed.rows),
        output_root=tmp_path / "out",
        profile="budget",
        settings=Settings(_env_file=None),
    )
    shutil.rmtree(path.parent / "photos")  # the run must use its own copy, also on resume

    store = RunStore.load(store.run_dir)
    generator, inspector = RecordingGenerator(), RecordingInspector()
    parts = stub_components(generator, inspector, AnalystByImage())
    result = BatchRunner(store, parts, cache_dir=tmp_path / "cards").run()

    assert result.status == "completed", result.problems
    one, two = (f"Item {n} on a pure white background." for n in (1, 2))
    assert generator.sent == {one: folder_ref, two: row_ref}
    assert inspector.cards == {one: folder_ref.hex(), two: row_ref.hex()}
    log = run_log_lines(store.state, store.job())
    assert "  reference for row 2: dairy/milk.png" in log


@pytest.mark.parametrize(
    ("reference", "extra_yaml", "message"),
    [
        ("milk.png", "", "needs reference_dir"),
        ("missing.png", "reference_dir: photos\n", "file not found"),
        ("../ref.png", "reference_dir: photos\n", "must be a path inside"),
        ("{outside}", "reference_dir: photos\n", "must be a path inside"),
        ("link.png", "reference_dir: photos\n", "must be a path inside"),
    ],
)
def test_bad_row_references_are_rejected(make_job, tmp_path, reference, extra_yaml, message):
    outside = tmp_path / "outside.png"
    Image.new("RGB", (8, 8)).save(outside)
    path = make_job(
        csv_text(reference.format(outside=outside)),
        references={"products": "ref.png"},
        extra_yaml=extra_yaml,
    )
    (path.parent / "photos").mkdir()
    (path.parent / "photos" / "link.png").symlink_to(outside)
    report, _ = validate_job(load_job(path))
    (issue,) = report.errors
    assert issue.code == "bad_row_reference" and issue.row_no == 1
    assert message in issue.message
