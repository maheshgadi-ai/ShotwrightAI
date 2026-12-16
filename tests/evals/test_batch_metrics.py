"""Batch metrics from saved run state: rounds, skips, recoveries, rejections, modes."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest

from shotwright.evals.batch_metrics import batch_metrics
from shotwright.schemas import (
    Attempt,
    CheckResult,
    Override,
    ReframeRecord,
    RowState,
    RunState,
    TextSuspect,
)

T0 = datetime(2026, 12, 1, 12, 0, tzinfo=UTC)


def at(seconds: float) -> datetime:
    return T0 + timedelta(seconds=seconds)


def attempt(index, seconds, passed, *failed, mode=None, reframed_at=None, **extra) -> Attempt:
    checks = [CheckResult(name=n, passed=False, detail="x", source="inspector") for n in failed]
    reframe = None
    if reframed_at is not None:
        reframe = ReframeRecord(
            original_file="o.png", original_sha256="0", scale=0.8, fill_before=0.9,
            fill_after=0.7, created_at=at(reframed_at),
        )  # fmt: skip
    return Attempt(
        index=index, image_file=f"a/{index}.png", cost_usd=0.05, passed=passed, checks=checks,
        reference_mode=mode, reframe=reframe, created_at=at(seconds), **extra,
    )  # fmt: skip


def row(no, status, attempts, **kw) -> RowState:
    return RowState(no=no, folder="products", file_name=f"{no}.jpg", status=status,
                    attempts=attempts, **kw)  # fmt: skip


SUSPECT = TextSuspect(id=1, text="Ab", confidence=0.6, box=(0, 0, 9, 9), ruling="text")
STATE = RunState(
    run_id="r",
    job_name="j",
    profile="budget",
    max_cost_usd=10,
    csv_sha256="0",
    rows=[
        # 1: passed first try (after an in-pipeline repair a second later); approved
        row(1, "approved", [attempt(1, 0, True, reframed_at=1)]),
        # 2: regenerated twice, then passed; approved
        row(
            2,
            "approved",
            [
                attempt(1, 10, False, "items_present"),
                attempt(2, 20, False, "no_extra_objects"),
                attempt(3, 30, True),
            ],
        ),
        # 3: skipped by the pipeline; later a recovery passed attempt 1; approved
        row(
            3,
            "approved",
            [
                attempt(1, 40, False, "margin"),
                attempt(2, 50, False, "fill"),
                attempt(3, 60, False, "margin", "fill"),
            ],
        ),
        # 4: passed, a person sent it back, the card-mode retry passed; approved
        row(
            4,
            "approved",
            [
                attempt(1, 70, True),
                attempt(2, 5000, False, mode="card"),
                attempt(3, 5010, True, mode="card"),
            ],
        ),
        # 5: passed, a person skipped it
        row(5, "skipped", [attempt(1, 80, True)], skip_reason="skipped in review"),
        # 6: skipped by the pipeline, then approved over the inspector
        row(
            6,
            "approved",
            [
                attempt(1, 90, False, "items_present"),
                attempt(2, 100, False, "items_present"),
                attempt(
                    3,
                    110,
                    False,
                    "items_present",
                    override=Override(reason="fine", findings=["items_present"]),
                ),
            ],
            chosen_index=3,
        ),
        # 7: skipped by the pipeline and still skipped
        row(
            7,
            "skipped",
            [attempt(i, 120 + i, False, "no_extra_objects") for i in (1, 2, 3)],
            skip_reason="3 attempt(s) failed; last: no_extra_objects: a pouch",
        ),
    ],
)
# Row 3 recovered: attempt 1 passed long after attempt 3 existed.
STATE.rows[2].attempts[0].passed = True
STATE.rows[2].attempts[0].reframe = attempt(1, 0, True, reframed_at=9000).reframe
# Text: approved row 2 had a suspect the inspector cleared; row 7 had one ruled text.
STATE.rows[1].attempts[2].checks.append(CheckResult(name="text", passed=True, suspects=[
    SUSPECT.model_copy(update={"ruling": "not_text"})]))  # fmt: skip
STATE.rows[6].attempts[0].checks.append(
    CheckResult(name="text_suspects", passed=False, suspects=[SUSPECT], source="inspector")
)


def test_rounds_skips_and_recoveries() -> None:
    m = batch_metrics(STATE, max_regenerations=2)
    assert (m.first_try_passed, m.first_try_reframed) == (3, 1)  # rows 1, 4, 5
    assert m.first_round_attempts == [1, 3, 3, 1, 1, 3, 3]
    assert m.regenerations_per_row == pytest.approx(8 / 7)  # 0+2+2+0+0+2+2
    assert (m.pipeline_skips, m.recovered) == (3, 2)  # rows 3, 6, 7; 3 and 6 approved
    assert m.skip_reasons == {"margin": 1, "fill": 1, "items_present": 1, "no_extra_objects": 1}
    assert m.skip_rate == pytest.approx(3 / 7)


def test_people_rejections_and_overrides() -> None:
    m = batch_metrics(STATE, max_regenerations=2)
    # rejected: row 4's first pass (sent back), row 5's pass (skipped in review)
    assert m.rejected_by_person == 2
    assert m.passed_shown == 1 + 1 + 1 + 2 + 1  # rows 1, 2, 3, 4 (two), 5; row 6 overridden
    assert m.overrides == 1


def test_text_modes_cost_and_time() -> None:
    m = batch_metrics(STATE, max_regenerations=2)
    assert (m.approved_with_suspects, m.suspects_on_approved, m.text_rulings) == (1, 1, 1)
    assert m.modes["card"].attempts == 2 and m.modes["card"].passed == 1
    assert m.modes["image"].extra_objects == 4  # row 2 once, row 7 three times
    assert m.approved == 5 and m.cost_per_approved == pytest.approx(STATE.spent_usd / 5)
    # gaps over ten minutes (the review before row 4's retry) don't count
    assert m.active_seconds == pytest.approx(123 + 10)
