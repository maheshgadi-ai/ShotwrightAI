"""The reference mode through a run: per run, per row sent back, and recorded per attempt."""

from __future__ import annotations

import csv
import io
from pathlib import Path

import pytest
from typer.testing import CliRunner

from fakes import StubGenerator, StubInspector, stub_components
from shotwright.config import Settings, get_settings
from shotwright.interfaces.cli import app
from shotwright.orchestrator import session
from shotwright.orchestrator.batch import BatchRunner
from shotwright.orchestrator.session import create_run
from shotwright.tools import RunStore, load_job, read_prompt_csv, select_rows
from shotwright.tools.export import export_run
from shotwright.tools.review import set_reference_mode
from shotwright.tools.run_store import RunStateError

COFFEE = "Filter coffee in a steel tumbler on a pure white background."
MILK = "A pouch of buttermilk on a pure white background."
APPLES = "Three red apples on a pure white background."
CSV = "no,folder,file_name,prompt\n" + "".join(
    f'{n},products,i{n}.png,"{p}"\n' for n, p in enumerate([COFFEE, MILK, APPLES], 1)
)
runner = CliRunner()


def make_run(make_job, root: Path, extra: str = "") -> RunStore:
    job = load_job(make_job(CSV, references={"products": "ref.png"}, extra_yaml=extra))
    parsed, _ = read_prompt_csv(job.csv, job.columns)
    return create_run(
        job,
        parsed,
        select_rows(parsed.rows),
        output_root=root,
        profile="budget",
        settings=Settings(_env_file=None),
    )


def run(store: RunStore, generator: StubGenerator, inspector=None) -> RunStore:
    parts = stub_components(generator, inspector or StubInspector())
    BatchRunner(store, parts, cache_dir=store.run_dir.parent / ".style-cards").run()
    return RunStore.load(store.run_dir)


def modes(store: RunStore, no: int) -> list[str | None]:
    return [a.reference_mode for a in store.state.row(no).attempts]


def test_each_attempt_records_the_run_mode(make_job, tmp_path) -> None:
    store = run(make_run(make_job, tmp_path / "a"), StubGenerator())
    assert modes(store, 1) == ["image"]
    card = make_run(make_job, tmp_path / "b", "generation:\n  reference_mode: card\n")
    generator = StubGenerator()
    card = run(card, generator, StubInspector(fail_prompts={MILK}))
    assert generator.modes == ["card"] * 5  # rows 1 and 3 once; row 2 three times
    assert modes(card, 2) == ["card", "card", "card"]
    card.set_row_status(1, "approved")
    manifest = export_run(card.run_dir, card.state, card.job(), make_zip=False).manifest
    rows = {r["no"]: r for r in csv.DictReader(io.StringIO(manifest.read_text()))}
    assert (rows["1"]["reference_mode"], rows["2"]["reference_mode"]) == ("card", "card")


def test_a_row_sent_back_in_card_mode_keeps_its_earlier_attempts(make_job, tmp_path) -> None:
    store = run(make_run(make_job, tmp_path / "out"), StubGenerator(), StubInspector({MILK}))
    assert modes(store, 2) == ["image"] * 3 and store.state.row(2).status == "skipped"
    for no in (1, 2):
        store.set_row_status(no, "pending")
    assert set_reference_mode(store, 2, "card") == "card"
    assert set_reference_mode(store, 1, None) == "image"  # back to the run's mode
    generator = StubGenerator()
    store = run(RunStore.load(store.run_dir), generator)
    assert modes(store, 2) == ["image"] * 3 + ["card"]
    assert modes(store, 1) == ["image", "image"]
    assert sorted(generator.modes) == ["card", "image"]
    assert store.state.row(3).attempts[0].reference_mode == "image"


def test_sending_a_row_back_without_a_mode_returns_it_to_the_run_mode(make_job, tmp_path):
    store = make_run(make_job, tmp_path / "out", "generation:\n  reference_mode: image\n")
    set_reference_mode(store, 2, "card")
    assert store.state.row(2).reference_mode == "card"
    assert set_reference_mode(store, 2, None) == "image"
    assert RunStore.load(store.run_dir).state.row(2).reference_mode is None


def test_an_unknown_mode_is_refused(make_job, tmp_path) -> None:
    store = make_run(make_job, tmp_path / "out")
    with pytest.raises(RunStateError, match="Unknown reference mode"):
        set_reference_mode(store, 1, "sketch")


def test_attempts_saved_before_modes_existed_load_without_one(make_job, tmp_path) -> None:
    store = run(make_run(make_job, tmp_path / "out"), StubGenerator())
    raw = (store.run_dir / "state.json").read_text().replace('"reference_mode":"image",', "")
    raw = raw.replace('"reference_mode": "image",', "")
    (store.run_dir / "state.json").write_text(raw)
    assert modes(RunStore.load(store.run_dir), 1) == [None]


# ---- the commands ---------------------------------------------------------------------


@pytest.fixture
def stubbed(monkeypatch: pytest.MonkeyPatch):
    generator = StubGenerator()
    get_settings.cache_clear()
    monkeypatch.setattr(
        session, "build_components", lambda *a: stub_components(generator, StubInspector({MILK}))
    )
    yield generator
    get_settings.cache_clear()


def test_run_and_review_set_the_mode(make_job, tmp_path, stubbed) -> None:
    job = make_job(CSV, references={"products": "ref.png"})
    out = tmp_path / "out"
    started = runner.invoke(
        app, ["run", str(job), "--output", str(out), "--yes", "--reference-mode", "card"]
    )
    assert started.exit_code == 0, started.output
    assert "reference:  sent as card" in started.output
    (run_dir,) = [p for p in out.iterdir() if p.is_dir() and not p.name.startswith(".")]
    store = RunStore.load(run_dir)
    assert store.job().generation.reference_mode == "card"  # resume keeps it
    assert modes(store, 1) == ["card"]

    back = runner.invoke(
        app, ["review", str(run_dir), "--regenerate", "1,2", "--reference-mode", "image"]
    )
    assert back.exit_code == 0, back.output
    assert "1 — pending (reference as image)" in back.output
    assert "2 — pending (reference as image)" in back.output
    plain = runner.invoke(app, ["review", str(run_dir), "--regenerate", "3"])
    assert "3 — pending (reference as card)" in plain.output
    state = RunStore.load(run_dir).state
    assert [state.row(n).reference_mode for n in (1, 2, 3)] == ["image", "image", None]

    stubbed.modes.clear()
    resumed = runner.invoke(app, ["resume", str(run_dir), "--yes"])
    assert resumed.exit_code == 0, resumed.output
    # rows run concurrently, so count the calls: 1 once and 2 three times as image, 3 as card
    assert sorted(stubbed.modes) == ["card"] + ["image"] * 4
    assert modes(RunStore.load(run_dir), 1) == ["card", "image"]


def test_the_mode_flag_needs_rows_sent_back(make_job, tmp_path, stubbed) -> None:
    job = make_job(CSV, references={"products": "ref.png"})
    out = tmp_path / "out"
    runner.invoke(app, ["run", str(job), "--output", str(out), "--yes"])
    (run_dir,) = [p for p in out.iterdir() if p.is_dir() and not p.name.startswith(".")]
    result = runner.invoke(app, ["review", str(run_dir), "--reference-mode", "card"])
    assert result.exit_code != 0 and "--regenerate" in result.output
