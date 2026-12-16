"""Reframing in the row pipeline, and recovering skipped rows from their saved images."""

from __future__ import annotations

from pathlib import Path

import pytest
from agentkit.llm import LLMError, RunUsage
from typer.testing import CliRunner

from fakes import CARD, NoText, StubAnalyst, StubGenerator, StubInspector, stub_components
from shotwright.config import Settings
from shotwright.interfaces.cli import app
from shotwright.interfaces.estimate_text import estimate_for
from shotwright.orchestrator.batch import BatchRunner, run_rows
from shotwright.orchestrator.costs import CostLedger
from shotwright.orchestrator.recover import recover_run
from shotwright.orchestrator.row_pipeline import RowPipeline
from shotwright.orchestrator.session import create_run
from shotwright.schemas import StyleCard
from shotwright.tools import RunStore, load_job, read_prompt_csv, select_rows
from shotwright.tools.measured import measure_runs

PROMPTS = [f"Item {n} on a pure white background." for n in (1, 2, 3)]
CSV = "no,folder,file_name,prompt\n" + "".join(
    f'{n},products,i{n}.jpg,"{p}"\n' for n, p in enumerate(PROMPTS, 1)
)
BUDGET = ("openai:gpt-image-2.6-flare (medium)", "anthropic:claude-sonnet-5-5")


def make_run(make_job, root: Path, *, reframe: bool = True) -> RunStore:
    job = load_job(
        make_job(CSV, references={"products": "ref.png"}, extra_yaml=f"reframe: {reframe}\n")
    )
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


def first_row(store: RunStore):
    return run_rows(store)[0]


# ---- in the pipeline ------------------------------------------------------------------


def test_a_too_large_image_is_reframed_within_its_first_attempt(make_job, tmp_path) -> None:
    store = make_run(make_job, tmp_path / "out")
    generator = StubGenerator(plan={PROMPTS[0]: ["too_large_intact"]})
    inspector = StubInspector()
    result = pipe(store, generator, inspector).process(first_row(store))
    assert result.status == "needs_review"
    assert len(generator.calls) == 1 and inspector.calls == 1  # no regeneration
    (attempt,) = result.attempts
    assert attempt.passed and attempt.reframe is not None
    assert attempt.image_file == "attempts/1-1-reframed.png"
    assert attempt.reframe.original_file == "attempts/1-1.png"
    assert (store.run_dir / "attempts/1-1.png").is_file()  # the original is kept
    assert attempt.reframe.scale == pytest.approx(0.70 / attempt.reframe.fill_before)
    assert {c.name for c in attempt.reframe.checks_before if not c.passed} >= {"fill"}
    names = [c.name for c in attempt.checks]
    assert "reframe" in names and "items_present" in names  # code, reframe, inspector
    assert all(c.passed for c in attempt.checks)


def test_an_edge_crop_still_regenerates(make_job, tmp_path) -> None:
    store = make_run(make_job, tmp_path / "out")
    generator = StubGenerator(plan={PROMPTS[0]: ["crop"]})
    result = pipe(store, generator, StubInspector()).process(first_row(store))
    first, second = result.attempts
    assert first.reframe is None and first.reframable is False and not first.passed
    assert second.passed and len(generator.calls) == 2


def test_with_reframing_off_it_regenerates_and_records_it_could_have(make_job, tmp_path) -> None:
    store = make_run(make_job, tmp_path / "out", reframe=False)
    generator = StubGenerator(plan={PROMPTS[0]: ["too_large_intact"]})
    result = pipe(store, generator, StubInspector()).process(first_row(store))
    first, _second = result.attempts
    assert first.reframe is None and first.reframable is True
    assert len(generator.calls) == 2


def test_resume_after_reframing_judges_the_reframed_image(make_job, tmp_path) -> None:
    store = make_run(make_job, tmp_path / "out")
    generator = StubGenerator(plan={PROMPTS[0]: ["too_large_intact"]})

    class Down(StubInspector):
        def run(self, data):
            raise LLMError("inspector down")

    with pytest.raises(LLMError):
        pipe(store, generator, Down()).process(first_row(store))
    saved = store.state.row(1).attempts[0]
    assert saved.awaiting_checks and saved.reframe is not None
    resumed = RunStore.load(store.run_dir)
    result = pipe(resumed, StubGenerator(), StubInspector()).process(first_row(resumed))
    (attempt,) = result.attempts
    assert attempt.passed and attempt.image_file == "attempts/1-1-reframed.png"
    assert [c.name for c in attempt.checks].count("reframe") == 1


# ---- recovering skipped rows ----------------------------------------------------------


def skipped_run(make_job, root: Path, plan: dict[str, list[str]]) -> RunStore:
    """A finished run made with reframing off, so too-large rows were skipped."""
    store = make_run(make_job, root, reframe=False)
    parts = stub_components(StubGenerator(plan=plan, cost=0.05), StubInspector(cost=0.01))
    BatchRunner(store, parts, cache_dir=root / ".style-cards").run()
    return RunStore.load(store.run_dir)


def recover(store: RunStore, inspector: StubInspector, **kw):
    generator = StubGenerator()
    factory = lambda *_a: stub_components(generator, inspector, StubAnalyst(cost=0))  # noqa: E731
    result = recover_run(
        store.run_dir,
        settings=Settings(_env_file=None),
        components=factory,
        detector=NoText(),
        **kw,
    )
    return result, generator


def test_skipped_rows_are_recovered_for_inspections_only(make_job, tmp_path) -> None:
    store = skipped_run(
        make_job,
        tmp_path / "out",
        {PROMPTS[0]: ["too_large_intact"] * 3, PROMPTS[1]: ["crop"] * 3},
    )
    assert [r.status for r in store.state.rows] == ["skipped", "skipped", "needs_review"]
    spent = store.state.spent_usd
    inspector = StubInspector(cost=0.01)
    result, generator = recover(store, inspector)
    assert result.recovered == [1]
    assert generator.calls == [] and inspector.calls == 1
    state = RunStore.load(store.run_dir).state
    assert [r.status for r in state.rows] == ["needs_review", "skipped", "needs_review"]
    assert state.spent_usd == pytest.approx(spent + 0.01)
    chosen = state.row(1).chosen
    assert chosen is not None and chosen.reframe is not None
    assert all(not c.ready for c in result.plan.rows[2])  # the crops
    assert all(a.reframable is False for a in state.row(2).attempts)


def test_a_dry_run_bills_nothing_and_changes_no_status(make_job, tmp_path) -> None:
    store = skipped_run(make_job, tmp_path / "out", {PROMPTS[0]: ["too_large_intact"] * 3})
    inspector = StubInspector()
    result, _ = recover(store, inspector, confirm=lambda _plan: False)
    assert result.plan.recoverable == [1] and not result.inspected
    assert inspector.calls == 0
    low, high = result.plan.cost_range
    assert low == pytest.approx(0.01) and high == pytest.approx(0.03)
    state = RunStore.load(store.run_dir).state
    assert state.row(1).status == "skipped"
    assert all(a.reframe is None and a.reframable for a in state.row(1).attempts)


def test_recovery_tries_the_next_attempt_when_the_inspector_fails_one(make_job, tmp_path) -> None:
    store = skipped_run(make_job, tmp_path / "out", {PROMPTS[0]: ["too_large_intact"] * 3})

    class FailOnce(StubInspector):
        def run(self, data):
            self.fail_prompts = {PROMPTS[0]} if self.calls == 0 else set()
            return super().run(data)

    inspector = FailOnce()
    result, _ = recover(store, inspector)
    assert result.recovered == [1] and inspector.calls == 2


def test_the_cli_shows_the_plan_and_stops_on_a_dry_run(make_job, tmp_path) -> None:
    store = skipped_run(make_job, tmp_path / "out", {PROMPTS[0]: ["too_large_intact"] * 3})
    result = CliRunner().invoke(app, ["reframe", str(store.run_dir), "--dry-run"])
    assert result.exit_code == 0, result.output
    assert "1 — recoverable" in result.output
    assert "attempt 1: scale 0.78, ready for the inspector" in result.output
    assert "Dry run: nothing was inspected or billed." in result.output


# ---- the estimate ---------------------------------------------------------------------


def test_reframable_failures_count_as_inspections_in_the_estimate(make_job, tmp_path) -> None:
    root = tmp_path / "out"
    for _ in range(8):  # 24 rows: every first attempt too large, then a good one
        make_run_with = make_run(make_job, root, reframe=False)
        plan = {p: ["too_large_intact"] for p in PROMPTS}
        parts = stub_components(StubGenerator(plan=plan, cost=0.04), StubInspector(cost=0.02))
        BatchRunner(make_run_with, parts, cache_dir=root / ".cards").run()
    m = measure_runs(
        root, generator_model=BUDGET[0], inspector_model=BUDGET[1], image_size="1024x1024"
    )
    assert (m.judged, m.failed, m.reframable, m.inspected) == (48, 24, 24, 24)
    job = load_job(make_job(CSV, references={"products": "ref.png"}))
    settings = Settings(_env_file=None)
    on = estimate_for(
        job, rows=10, references=1, profile="budget", settings=settings, output_root=root
    )
    off_job = job.model_copy(update={"reframe": job.reframe.model_copy(update={"enabled": False})})
    off = estimate_for(
        off_job, rows=10, references=1, profile="budget", settings=settings, output_root=root
    )
    assert off.expected_attempts == pytest.approx(1 + 0.5 + 0.25)
    assert on.expected_attempts == pytest.approx(1.0)  # every inspection passed
    assert "24 reframable failures counted as inspections" in on.basis["rates"]


def test_a_row_still_failing_after_reframing_says_why(make_job, tmp_path) -> None:
    store = skipped_run(make_job, tmp_path / "out", {PROMPTS[0]: ["too_large_intact"] * 3})
    result, _ = recover(store, StubInspector(fail_prompts={PROMPTS[0]}))
    assert result.recovered == []
    row = RunStore.load(store.run_dir).state.row(1)
    assert row.status == "skipped"
    assert row.skip_reason.startswith("reframed, still failed; last: items_present")
