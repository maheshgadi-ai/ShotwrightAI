"""Export: only approved rows, in the requested format and place, with a manifest, the CSV
with `done` filled in, a zip, and the source CSV changed only when safe and asked."""

from __future__ import annotations

import csv
import io
import zipfile
from pathlib import Path

import pytest
from PIL import Image

from fakes import stub_components
from shotwright.config import Settings
from shotwright.orchestrator.batch import BatchRunner
from shotwright.orchestrator.session import create_run
from shotwright.tools import RunStore, load_job, read_prompt_csv, select_rows
from shotwright.tools.export import (
    MANIFEST_COLUMNS,
    ExportError,
    done_csv,
    export_run,
)
from shotwright.tools.paths import OverwriteDecisionNeeded

CSV = (
    "﻿no,folder,file_name,prompt,done,notes\r\n"
    '2,products,bananas.jpg,"Ripe bananas on a pure white background.",,keep me\r\n'
    '1,products,apples.png,"Red apples on a pure white background.",,\r\n'
    '3,categories,fruit.webp,"Fruit on a pure white background.",,"a, b"\r\n'
)


@pytest.fixture
def finished(make_job, tmp_path: Path) -> RunStore:
    """A run whose three rows all passed and await review."""
    job = load_job(make_job(csv_bytes=CSV.encode("utf-8")))
    parsed, _ = read_prompt_csv(job.csv, job.columns)
    store = create_run(
        job,
        parsed,
        select_rows(parsed.rows),
        output_root=tmp_path / "out",
        profile="budget",
        settings=Settings(_env_file=None),
    )
    BatchRunner(store, stub_components(), cache_dir=tmp_path / "cards").run()
    return RunStore.load(store.run_dir)


def export(store: RunStore, **kw):
    return export_run(store.run_dir, store.state, store.job(), **kw)


def manifest(path: Path) -> list[dict[str, str]]:
    return list(csv.DictReader(io.StringIO(path.read_text("utf-8"))))


def test_only_approved_rows_are_exported_in_their_format(finished: RunStore) -> None:
    finished.set_row_status(1, "approved")
    finished.set_row_status(2, "approved")
    result = export(finished)
    run = finished.run_dir
    assert sorted(p.relative_to(run).as_posix() for p in result.written) == [
        "products/apples.png",
        "products/bananas.jpg",
    ]
    assert Image.open(run / "products/bananas.jpg").format == "JPEG"
    assert Image.open(run / "products/apples.png").format == "PNG"
    assert not (run / "categories").exists()  # row 3 awaits review: not exported
    rows = {r["no"]: r for r in manifest(result.manifest)}
    assert list(rows["1"]) == list(MANIFEST_COLUMNS)
    assert rows["2"]["exported_to"] == "products/bananas.jpg"
    assert rows["3"]["status"] == "needs_review" and rows["3"]["exported_to"] == ""
    assert rows["1"]["checks"] == "all 14 passed"
    assert float(rows["1"]["image_cost_usd"]) == pytest.approx(0.05)
    assert float(rows["1"]["inspection_cost_usd"]) == pytest.approx(0.01)
    # one analysis per folder ($0.02), split over that folder's rows
    assert float(rows["1"]["analysis_cost_usd"]) == pytest.approx(0.01)
    assert float(rows["3"]["analysis_cost_usd"]) == pytest.approx(0.02)
    assert float(rows["1"]["cost_usd"]) == pytest.approx(0.07)
    total = sum(float(r["cost_usd"]) for r in rows.values())
    assert total == pytest.approx(finished.state.spent_usd)


def test_done_csv_keeps_everything_but_done(finished: RunStore) -> None:
    finished.set_row_status(2, "approved")
    data = export(finished).done_csv.read_bytes()
    assert data.startswith(b"\xef\xbb\xbf") and b"\r\n" in data
    rows = list(csv.DictReader(io.StringIO(data.decode("utf-8-sig"))))
    assert [(r["no"], r["done"], r["notes"]) for r in rows] == [
        ("2", "yes", "keep me"),
        ("1", "", ""),
        ("3", "", "a, b"),
    ]
    assert rows[0]["prompt"] == "Ripe bananas on a pure white background."


def test_a_missing_done_column_is_added(finished: RunStore) -> None:
    original = b"no,folder,file_name,prompt\n1,products,a.png,x\n2,products,b.png,y\n"
    out = done_csv(original, finished.job(), {2}).decode()
    assert out == "no,folder,file_name,prompt,done\n1,products,a.png,x,\n2,products,b.png,y,yes\n"


def test_existing_files_follow_the_policy(finished: RunStore, tmp_path: Path) -> None:
    finished.set_row_status(1, "approved")
    target = tmp_path / "elsewhere"
    (target / "products").mkdir(parents=True)
    (target / "products/apples.png").write_bytes(b"old")
    with pytest.raises(OverwriteDecisionNeeded):
        export(finished, target=target)
    assert export(finished, target=target, policy="skip").skipped
    assert (target / "products/apples.png").read_bytes() == b"old"
    kept = export(finished, target=target, policy="keep_both")
    assert kept.written == [target / "products/apples-2.png"]
    export(finished, target=target, policy="overwrite")
    assert (target / "products/apples.png").read_bytes() != b"old"


def test_zip_holds_images_manifest_and_csv(finished: RunStore) -> None:
    finished.set_row_status(1, "approved")
    result = export(finished)
    with zipfile.ZipFile(result.zip_file) as archive:
        assert sorted(archive.namelist()) == [
            "manifest.csv",
            "products/apples.png",
            "prompts-done.csv",
        ]
    assert export(finished, make_zip=False, policy="overwrite").zip_file is None


def test_source_csv_is_updated_only_when_asked_and_unchanged(finished: RunStore) -> None:
    finished.set_row_status(1, "approved")
    source = Path(finished.state.source_csv)
    before = source.read_bytes()
    export(finished)
    assert source.read_bytes() == before  # not asked
    assert export(finished, policy="overwrite", update_source=True).source_updated
    assert b"1,products,apples.png" in source.read_bytes()
    assert source.read_bytes() != before
    # now the source differs from the CSV the run started with: refuse
    with pytest.raises(ExportError, match="has changed since the run started"):
        export(finished, policy="overwrite", update_source=True)
