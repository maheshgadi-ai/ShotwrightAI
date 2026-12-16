"""Run state: created once, saved after every change, resumed without paying twice."""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path

import pytest

from shotwright.schemas import CheckResult
from shotwright.tools import (
    RunStateError,
    RunStore,
    load_job,
    read_prompt_csv,
    run_store,
    select_rows,
)


@pytest.fixture
def store(make_job, tmp_path: Path) -> RunStore:
    job = load_job(make_job())
    parsed, _ = read_prompt_csv(job.csv, job.columns)
    run_dir = tmp_path / "runs" / "r1"
    run_dir.mkdir(parents=True)
    return RunStore.create(run_dir, job, parsed, select_rows(parsed.rows), profile="budget")


def test_create_writes_a_self_contained_run(store: RunStore) -> None:
    run = store.run_dir
    assert sorted(p.name for p in run.iterdir()) == [
        "input.csv",
        "job.yaml",
        "references",
        "state.json",
    ]
    assert sorted(p.name for p in (run / "references").iterdir()) == [
        "categories.png",
        "products.jpg",
    ]
    job = store.job()
    assert job.csv == run / "input.csv"
    assert all(p.is_relative_to(run) for p in job.references.values())
    state = store.state
    assert [r.no for r in state.rows] == [1, 2]  # row 3 is done, so not selected
    assert state.status == "created" and state.max_cost_usd == 10.0


def test_resume_after_a_crash_continues_from_the_next_unfinished_row(store: RunStore) -> None:
    store.set_row_status(1, "in_progress")
    store.record_image(1, b"png-bytes", extension="png", cost_usd=0.04)
    store.record_verdict(1, 1, [CheckResult(name="margin", passed=True)], passed=True)
    store.set_row_status(1, "needs_review")
    store.set_row_status(2, "in_progress")
    store.record_image(2, b"paid-but-unchecked", extension="png", cost_usd=0.05)
    # The process dies here. A new process opens the run folder:
    resumed = RunStore.load(store.run_dir)
    state = resumed.state
    assert [r.no for r in state.unfinished()] == [2]
    row = state.next_unfinished()
    assert row.status == "in_progress"
    attempt = row.attempts[-1]
    assert attempt.awaiting_checks  # check the saved image; don't pay for a new one
    assert (store.run_dir / attempt.image_file).read_bytes() == b"paid-but-unchecked"
    assert state.spent_usd == pytest.approx(0.09)
    assert resumed.attempts_left(2, max_regenerations=2) == 2


def test_failed_calls_count_toward_attempts_and_cost(store: RunStore) -> None:
    store.record_failed_call(1, error="rate limited", cost_usd=0.0)
    store.record_failed_call(1, error="server error", cost_usd=0.01)
    assert store.attempts_left(1, max_regenerations=2) == 1
    assert store.state.spent_usd == pytest.approx(0.01)
    assert store.state.row(1).attempts[1].failure_reasons == ["server error"]


def test_status_changes_are_checked(store: RunStore) -> None:
    with pytest.raises(RunStateError, match="cannot go from pending to approved"):
        store.set_row_status(1, "approved")  # only a reviewed image can be approved
    with pytest.raises(RunStateError, match="needs a reason"):
        store.set_row_status(1, "skipped")
    row = store.set_row_status(1, "skipped", reason="text on packaging")
    assert row.log_line == "1 — SKIPPED (text on packaging)"
    assert store.set_row_status(1, "pending").skip_reason is None


def test_every_change_is_saved_immediately(store: RunStore) -> None:
    store.set_run_status("running")
    store.set_row_status(2, "in_progress")
    saved = json.loads((store.run_dir / "state.json").read_text(encoding="utf-8"))
    assert saved["status"] == "running"
    assert saved["rows"][1]["status"] == "in_progress"


def test_state_copy_cannot_change_the_store(store: RunStore) -> None:
    store.state.rows[0].status = "approved"
    assert store.state.rows[0].status == "pending"


def test_concurrent_attempts_are_all_kept(store: RunStore, monkeypatch: pytest.MonkeyPatch) -> None:
    # Slow every write down so unsynchronised threads would interleave inside the store.
    real_write = run_store.atomic_write

    def slow_write(*args, **kwargs):
        time.sleep(0.002)
        return real_write(*args, **kwargs)

    monkeypatch.setattr(run_store, "atomic_write", slow_write)

    def work(no: int) -> None:
        for _ in range(5):
            store.record_image(no, b"x", extension="png", cost_usd=0.01)

    threads = [threading.Thread(target=work, args=(no,)) for no in (1, 1, 2, 2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    state = RunStore.load(store.run_dir).state
    assert [len(r.attempts) for r in state.rows] == [10, 10]
    assert [a.index for a in state.row(1).attempts] == list(range(1, 11))
    assert len(list((store.run_dir / "attempts").iterdir())) == 20


def test_originals_can_change_after_the_run_starts(store: RunStore, make_job) -> None:
    original = make_job().parent
    (original / "prompts.csv").write_text("changed", encoding="utf-8")
    (original / "ref-products.jpg").unlink()
    resumed = RunStore.load(store.run_dir)
    assert resumed.job().references["products"].is_file()


def test_tampered_or_damaged_runs_are_refused(store: RunStore, tmp_path: Path) -> None:
    (store.run_dir / "input.csv").write_text("edited", encoding="utf-8")
    with pytest.raises(RunStateError, match="changed after the run started"):
        RunStore.load(store.run_dir)
    (store.run_dir / "state.json").write_text("{not json", encoding="utf-8")
    with pytest.raises(RunStateError, match="Damaged"):
        RunStore.load(store.run_dir)
    with pytest.raises(RunStateError, match="Not a run folder"):
        RunStore.load(tmp_path)


def test_create_refuses_non_empty_folder_and_bad_rows(make_job, tmp_path: Path) -> None:
    job = load_job(make_job())
    parsed, _ = read_prompt_csv(job.csv, job.columns)
    busy = tmp_path / "busy"
    busy.mkdir()
    (busy / "x").write_text("")
    with pytest.raises(RunStateError, match="not empty"):
        RunStore.create(busy, job, parsed, parsed.rows, profile="budget")
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(RunStateError, match="at least one row"):
        RunStore.create(empty, job, parsed, [], profile="budget")
    with pytest.raises(RunStateError, match="unique"):
        RunStore.create(empty, job, parsed, parsed.rows[:1] * 2, profile="budget")


def test_crash_between_saving_state_and_image_keeps_the_cost(
    store: RunStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    real = run_store.atomic_write

    def crash_on_images(path, data, *, root):
        if "attempts" in path.parts:
            raise KeyboardInterrupt  # the process stops right after the state was saved
        return real(path, data, root=root)

    monkeypatch.setattr(run_store, "atomic_write", crash_on_images)
    with pytest.raises(KeyboardInterrupt):
        store.record_image(1, b"\x89PNG...", extension="png", cost_usd=0.09)
    monkeypatch.setattr(run_store, "atomic_write", real)

    loaded = RunStore.load(store.run_dir)
    assert loaded.state.row(1).attempts[0].awaiting_checks  # load alone never writes
    assert loaded.repair() == 1
    attempt = RunStore.load(store.run_dir).state.row(1).attempts[0]
    assert attempt.image_file is None and attempt.error.startswith("image lost")
    assert attempt.cost_usd == 0.09  # still counted against the cap
    assert loaded.attempts_left(1, max_regenerations=2) == 2
    assert loaded.repair() == 0


def test_a_regeneration_asked_by_a_person_starts_a_new_round(store: RunStore) -> None:
    for _ in range(3):
        attempt = store.record_image(1, b"img", extension="png", cost_usd=0.05)
        store.record_verdict(1, attempt.index, [], passed=False)
    store.set_row_status(1, "in_progress")
    store.set_row_status(1, "skipped", reason="3 attempts failed")
    assert store.attempts_left(1, max_regenerations=2) == 0
    store.set_row_status(1, "pending")
    assert store.attempts_left(1, max_regenerations=2) == 3
    assert len(store.state.row(1).attempts) == 3  # earlier attempts are kept


def test_inspection_and_analysis_costs_are_recorded(store: RunStore) -> None:
    attempt = store.record_image(1, b"img", extension="png", cost_usd=0.05)
    store.record_verdict(1, attempt.index, [], passed=True, inspection_cost_usd=0.011)
    store.record_analysis("products", 0.03)
    store.record_analysis("products", 0.0)  # a cached card costs nothing
    state = RunStore.load(store.run_dir).state
    assert state.row(1).cost_usd == pytest.approx(0.061)
    assert state.analysis_cost_usd == {"products": pytest.approx(0.03)}
    assert state.spent_usd == pytest.approx(0.091)
    assert state.analysis_share(state.row(1)) == pytest.approx(0.03 / 2)  # two product rows
