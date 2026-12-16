"""Run state models: log lines, costs, and which rows still need work."""

from __future__ import annotations

from shotwright.schemas import Attempt, CheckResult, RowState, RunState


def _state(*rows: RowState) -> RunState:
    return RunState(
        run_id="r", job_name="j", profile="budget", max_cost_usd=5, csv_sha256="x", rows=list(rows)
    )


def test_log_lines() -> None:
    done = RowState(no=4, folder="products", file_name="apples.jpg", status="needs_review")
    skipped = RowState(
        no=5, folder="products", file_name="pears.jpg", status="skipped", skip_reason="text found"
    )
    assert done.log_line == "4 — products/apples.jpg"
    assert skipped.log_line == "5 — SKIPPED (text found)"


def test_spent_counts_every_paid_attempt() -> None:
    row = RowState(
        no=1,
        folder="f",
        file_name="a.jpg",
        attempts=[
            Attempt(index=1, image_file="attempts/1-1.png", cost_usd=0.04, passed=False),
            Attempt(index=2, image_file="attempts/1-2.png", cost_usd=0.05),  # never checked
            Attempt(index=3, error="timeout", cost_usd=0.0),
        ],
    )
    assert _state(row).spent_usd == 0.09
    assert row.attempts[1].awaiting_checks
    assert not row.attempts[0].awaiting_checks
    assert not row.attempts[2].awaiting_checks


def test_unfinished_rows_in_order() -> None:
    rows = [
        RowState(no=1, folder="f", file_name="a.jpg", status="approved"),
        RowState(no=2, folder="f", file_name="b.jpg", status="in_progress"),
        RowState(no=3, folder="f", file_name="c.jpg", status="skipped", skip_reason="x"),
        RowState(no=4, folder="f", file_name="d.jpg"),
    ]
    state = _state(*rows)
    assert [r.no for r in state.unfinished()] == [2, 4]
    assert state.next_unfinished().no == 2
    assert state.counts() == {"approved": 1, "in_progress": 1, "skipped": 1, "pending": 1}


def test_failure_reasons() -> None:
    attempt = Attempt(
        index=1,
        checks=[
            CheckResult(name="margin", passed=False, detail="touches left edge"),
            CheckResult(name="text", passed=True),
            CheckResult(name="logo", passed=False, source="inspector"),
        ],
    )
    assert attempt.failure_reasons == ["margin: touches left edge", "logo"]
