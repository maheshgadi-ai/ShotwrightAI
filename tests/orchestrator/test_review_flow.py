"""Counts in the pipeline, a person's override, and fill normalization."""

from __future__ import annotations

import csv
import io
from pathlib import Path

import pytest
from agentkit.llm import RunUsage
from typer.testing import CliRunner

from fakes import CARD, NoText, StubAnalyst, StubGenerator, StubInspector, stub_components
from shotwright.config import Settings
from shotwright.interfaces.cli import app
from shotwright.orchestrator.batch import BatchRunner, run_rows
from shotwright.orchestrator.costs import CostLedger
from shotwright.orchestrator.normalize import normalize_run
from shotwright.orchestrator.row_pipeline import RowPipeline
from shotwright.orchestrator.session import create_run
from shotwright.schemas import StyleCard
from shotwright.tools import RunStore, load_job, read_prompt_csv, select_rows
from shotwright.tools.export import export_run
from shotwright.tools.review import approve_override
from shotwright.tools.run_store import RunStateError

CARROTS = "A bunch of six fresh orange carrots on a pure white background."
EGGS = "A pack of 6 brown eggs on a pure white background."
APPLES = "Three red apples on a pure white background."
PROMPTS = [CARROTS, EGGS, APPLES]
CSV = "no,folder,file_name,prompt\n" + "".join(
    f'{n},products,i{n}.png,"{p}"\n' for n, p in enumerate(PROMPTS, 1)
)
SEVEN_CARROTS = {"phrase": "six fresh orange carrots", "item": "carrots", "detail": "counted"}
SEVEN_EGGS = {"phrase": "A pack of 6 brown eggs", "item": "eggs", "detail": "counted"}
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


def pipe(store: RunStore, generator, inspector) -> RowPipeline:
    return RowPipeline(
        store=store,
        job=store.job(),
        generator=generator,
        inspector=inspector,
        style_cards={"products": StyleCard(**CARD)},
        ledger=CostLedger(store, RunUsage()),
        detector=NoText(),
    )


def row(store: RunStore, no: int):
    return run_rows(store)[no - 1]


def finished(make_job, root: Path, *, inspector: StubInspector, plan=None, extra="") -> RunStore:
    store = make_run(make_job, root, extra)
    parts = stub_components(StubGenerator(plan=plan or {}), inspector)
    BatchRunner(store, parts, cache_dir=root / ".style-cards").run()
    return RunStore.load(store.run_dir)


# ---- counts ---------------------------------------------------------------------------


def test_a_loose_group_one_off_passes_with_a_note(make_job, tmp_path) -> None:
    store = make_run(make_job, tmp_path / "out")
    inspector = StubInspector(counts={CARROTS: [{**SEVEN_CARROTS, "asked": 6, "found": 7}]})
    result = pipe(store, StubGenerator(), inspector).process(row(store, 1))
    assert result.status == "needs_review" and len(result.attempts) == 1
    (counted,) = [c for c in result.attempts[0].checks if c.name == "count"]
    assert counted.passed and "found 7, asked 6" in counted.detail and "note" in counted.detail


def test_a_sold_count_one_off_fails_and_regenerates(make_job, tmp_path) -> None:
    store = make_run(make_job, tmp_path / "out")
    inspector = StubInspector(counts={EGGS: [{**SEVEN_EGGS, "asked": 6, "found": 7}]})
    result = pipe(store, StubGenerator(), inspector).process(row(store, 2))
    assert result.status == "skipped" and len(result.attempts) == 3
    assert "count: eggs: found 7, asked 6 (sold, exact): FAIL" in result.skip_reason


def test_the_job_sets_the_tolerance(make_job, tmp_path) -> None:
    store = make_run(make_job, tmp_path / "out", "checks:\n  count_tolerance: 0\n")
    inspector = StubInspector(counts={CARROTS: [{**SEVEN_CARROTS, "asked": 6, "found": 7}]})
    result = pipe(store, StubGenerator(), inspector).process(row(store, 1))
    assert result.status == "skipped"


# ---- a person's override --------------------------------------------------------------


def test_a_person_can_approve_an_attempt_the_inspector_failed(make_job, tmp_path) -> None:
    store = finished(make_job, tmp_path / "out", inspector=StubInspector(fail_prompts={APPLES}))
    assert store.state.row(3).status == "skipped"
    approved = approve_override(store, 3, 1, "  count off by one  ")
    assert approved.status == "approved" and approved.chosen_index == 1
    assert approved.chosen is not None and approved.chosen.index == 1
    override = approved.attempts[0].override
    assert override.reason == "count off by one" and override.findings == ["items_present"]
    for no in (1, 2):
        store.set_row_status(no, "approved")
    result = export_run(store.run_dir, store.state, store.job(), make_zip=False)
    rows = {r["no"]: r for r in csv.DictReader(io.StringIO(result.manifest.read_text()))}
    assert rows["3"]["override_reason"] == "count off by one"
    assert rows["3"]["checks"] == "overridden by a person: items_present"
    assert rows["3"]["exported_to"] == "products/i3.png"
    assert rows["1"]["override_reason"] == ""


def test_code_check_failures_cannot_be_overridden(make_job, tmp_path) -> None:
    store = finished(make_job, tmp_path / "out", inspector=StubInspector(), plan={APPLES: ["crop"]})
    first = store.state.row(3).attempts[0]
    assert not first.passed and first.reframe is None
    with pytest.raises(RunStateError, match="failed code checks \\(margin"):
        approve_override(store, 3, 1, "looks fine to me")


def test_an_override_needs_a_reason_and_a_failed_attempt(make_job, tmp_path) -> None:
    store = finished(make_job, tmp_path / "out", inspector=StubInspector(fail_prompts={APPLES}))
    with pytest.raises(RunStateError, match="reason"):
        approve_override(store, 3, 1, "   ")
    with pytest.raises(RunStateError, match="passed"):
        approve_override(store, 1, 1, "why not")
    with pytest.raises(RunStateError, match="no attempt 9"):
        approve_override(store, 3, 9, "typo")


def test_sending_an_overridden_row_back_clears_the_choice(make_job, tmp_path) -> None:
    store = finished(make_job, tmp_path / "out", inspector=StubInspector(fail_prompts={APPLES}))
    approve_override(store, 3, 2, "fine")
    row3 = store.set_row_status(3, "pending")
    assert row3.chosen_index is None and row3.chosen is None


def test_the_review_command_overrides_with_a_required_reason(make_job, tmp_path) -> None:
    store = finished(make_job, tmp_path / "out", inspector=StubInspector(fail_prompts={APPLES}))
    run_dir = str(store.run_dir)
    missing = runner.invoke(app, ["review", run_dir, "--approve", "3", "--attempt", "1"])
    assert missing.exit_code != 0 and "--reason" in missing.output
    two = runner.invoke(
        app, ["review", run_dir, "--approve", "1,3", "--attempt", "1", "--reason", "x"]
    )
    assert two.exit_code != 0 and "exactly one row" in two.output
    ok = runner.invoke(
        app,
        ["review", run_dir, "--approve", "3", "--attempt", "1", "--reason", "count off by one"],
    )
    assert ok.exit_code == 0, ok.output
    assert "3 — approved attempt 1 over the inspector (items_present): count off by one" in (
        ok.output
    )
    assert RunStore.load(store.run_dir).state.row(3).status == "approved"


# ---- fill normalization ---------------------------------------------------------------


def test_a_passing_image_above_the_band_is_normalized_before_inspection(make_job, tmp_path) -> None:
    store = make_run(make_job, tmp_path / "out")
    inspector = StubInspector()
    generator = StubGenerator(plan={CARROTS: ["fill80"]})
    result = pipe(store, generator, inspector).process(row(store, 1))
    (attempt,) = result.attempts
    assert attempt.passed and attempt.reframe is not None
    assert attempt.reframe.reason == "normalize"
    assert attempt.reframe.fill_before == pytest.approx(0.80, abs=0.01)
    assert attempt.reframe.scale == pytest.approx(0.70 / attempt.reframe.fill_before)
    assert inspector.paths == [str(store.run_dir / "attempts/1-1-reframed.png")]
    assert (store.run_dir / "attempts/1-1.png").is_file()
    assert any(c.name == "reframe" and c.detail.startswith("normalized") for c in attempt.checks)


def test_within_the_band_or_switched_off_nothing_changes(make_job, tmp_path) -> None:
    store = make_run(make_job, tmp_path / "a")
    result = pipe(store, StubGenerator(), StubInspector()).process(row(store, 1))  # fill 74%
    assert result.attempts[0].reframe is None
    off = make_run(make_job, tmp_path / "b", "reframe:\n  normalize_fill: false\n")
    plan = {CARROTS: ["fill80"]}
    result = pipe(off, StubGenerator(plan=plan), StubInspector()).process(row(off, 1))
    assert result.attempts[0].reframe is None and result.attempts[0].passed


def normalize(store: RunStore, inspector: StubInspector, **kw):
    factory = lambda *_a: stub_components(StubGenerator(), inspector, StubAnalyst(0))  # noqa: E731
    return normalize_run(
        store.run_dir,
        settings=Settings(_env_file=None),
        components=factory,
        detector=NoText(),
        **kw,
    )


def test_an_existing_run_is_normalized_for_inspections_only(make_job, tmp_path) -> None:
    plan = {CARROTS: ["fill80"], EGGS: ["fill80"], APPLES: ["fill80"]}
    store = finished(
        make_job,
        tmp_path / "out",
        inspector=StubInspector(),
        plan=plan,
        extra="reframe:\n  normalize_fill: false\n",
    )
    store.set_row_status(3, "approved")  # a person approved it: left alone
    spent = store.state.spent_usd
    dry = normalize(store, StubInspector(), confirm=lambda _c: False)
    assert [c.no for c in dry.candidates] == [1, 2] and not dry.inspected
    assert RunStore.load(store.run_dir).state.spent_usd == pytest.approx(spent)

    inspector = StubInspector(fail_prompts={EGGS}, cost=0.01)
    lines: list[str] = []
    result = normalize(store, inspector, on_line=lines.append)
    assert result.normalized == [1] and inspector.calls == 2
    assert lines[0].startswith("1 — normalized: scale 0.88, fill 80% -> 70%; original ")
    assert lines[1].startswith("2 — normalized copy failed, original kept")
    assert all("normalized: normalized" not in line for line in lines)
    state = RunStore.load(store.run_dir).state
    assert state.row(1).chosen.reframe.reason == "normalize"
    assert state.row(1).chosen.inspections == 2  # the original's and the copy's
    assert state.row(2).chosen.inspections == 2  # the failed copy's call is counted too
    assert state.row(2).chosen.reframe is None and state.row(2).chosen.passed  # original kept
    assert state.row(3).chosen.reframe is None
    assert state.spent_usd == pytest.approx(spent + 0.02)
    assert not list((store.run_dir / "attempts").glob("*trial*"))
