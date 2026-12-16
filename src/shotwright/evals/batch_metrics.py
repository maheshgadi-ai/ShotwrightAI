"""Batch metrics from a finished run's saved state. Free: no model is called.

An attempt *passed in time* if it passed before the next attempt was made: a pass the
pipeline acted on. (A later recovery by reframing passes old attempts after newer ones
exist; those count as recovered, not as first-round passes.) A row's first round is its
attempts up to its first pass in time, else up to the regeneration limit; a first round with
no pass is a pipeline skip, whatever happened to the row later. A passed image a person
rejected is one followed by a newer attempt (the row was sent back) or left on a row they
skipped. Time is active time between saved attempts: gaps over ten minutes (pauses, review)
are left out.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from itertools import pairwise

from shotwright.schemas import Attempt, RowState, RunState

PAUSE = timedelta(minutes=10)
PIPELINE_SKIP = "attempt(s) failed"  # how the pipeline's own skip reasons read


@dataclass
class ModeStats:
    attempts: int = 0
    passed: int = 0
    extra_objects: int = 0  # the inspector's no_extra_objects failed (a leak proxy)


@dataclass
class BatchMetrics:
    run_id: str
    profile: str
    generator: str
    inspector: str
    rows: int
    statuses: dict[str, int]
    first_try_passed: int
    first_try_reframed: int  # of those, passed only after reframing
    first_round_attempts: list[int]
    pipeline_skips: int  # rows whose first round had no pass
    recovered: int  # of those, approved later (reframed, overridden or sent back)
    skip_reasons: Counter[str]
    failed_checks: Counter[str]
    spent_usd: float
    active_seconds: float
    passed_shown: int  # passed images a person has decided on
    rejected_by_person: int
    overrides: int
    approved_with_suspects: int
    suspects_on_approved: int
    text_rulings: int  # suspects the inspector ruled to be text (each failed its image)
    modes: dict[str, ModeStats] = field(default_factory=dict)

    @property
    def approved(self) -> int:
        return self.statuses.get("approved", 0)

    @property
    def first_try_rate(self) -> float:
        return self.first_try_passed / self.rows if self.rows else 0.0

    @property
    def regenerations_per_row(self) -> float:
        rounds = self.first_round_attempts
        return sum(n - 1 for n in rounds) / len(rounds) if rounds else 0.0

    @property
    def skip_rate(self) -> float:
        return self.pipeline_skips / self.rows if self.rows else 0.0

    @property
    def cost_per_approved(self) -> float | None:
        return self.spent_usd / self.approved if self.approved else None

    @property
    def seconds_per_approved(self) -> float | None:
        return self.active_seconds / self.approved if self.approved else None

    @property
    def rejection_rate(self) -> float | None:
        return self.rejected_by_person / self.passed_shown if self.passed_shown else None


def passed_at(attempt: Attempt) -> datetime:
    """When the attempt passed: when it was made, or when a repair reframed it."""
    if attempt.reframe is not None and attempt.reframe.reason == "repair":
        return attempt.reframe.created_at
    return attempt.created_at


def first_round(row: RowState, limit: int) -> tuple[list[Attempt], bool]:
    """The row's first-round attempts, and whether the round ended on a pass in time."""
    attempts = row.attempts
    for i, attempt in enumerate(attempts[:limit]):
        later = attempts[i + 1] if i + 1 < len(attempts) else None
        if attempt.passed and (later is None or passed_at(attempt) <= later.created_at):
            return attempts[: i + 1], True
    return attempts[:limit], False


def rejected_passes(row: RowState) -> int:
    """Passed images a person turned down: sent back (a newer attempt exists), or the
    latest pass on a row they skipped."""
    passes = [a for a in row.attempts if a.passed]
    newest = row.attempts[-1].created_at if row.attempts else None
    count = sum(1 for a in passes if newest is not None and newest > passed_at(a))
    if row.status == "skipped" and passes and PIPELINE_SKIP not in (row.skip_reason or ""):
        count += 1
    return count


def _active_seconds(state: RunState) -> float:
    times = sorted(a.created_at for r in state.rows for a in r.attempts)
    gaps = (b - a for a, b in pairwise(times))
    return sum(g.total_seconds() for g in gaps if g <= PAUSE)


def _check_name(reason: str) -> str:
    return reason.split(":", 1)[0].strip()


def batch_metrics(state: RunState, max_regenerations: int) -> BatchMetrics:
    limit = max_regenerations + 1
    statuses = Counter(r.status for r in state.rows)
    rounds, skip_reasons, failed = [], Counter(), Counter()
    first_ok = first_reframed = skips = recovered = 0
    shown = rejected = overrides = with_suspects = suspects = rulings = 0
    modes: dict[str, ModeStats] = {}
    for row in state.rows:
        judged = [a for a in row.attempts if a.passed is not None]
        if not judged:
            continue
        opening, ended_on_pass = first_round(row, limit)
        rounds.append(len(opening))
        if ended_on_pass and len(opening) == 1:
            first_ok += 1
            reframe = opening[0].reframe
            first_reframed += reframe is not None and reframe.reason == "repair"
        if not ended_on_pass and len(opening) == limit:
            skips += 1
            recovered += row.status == "approved"
            skip_reasons.update({_check_name(r) for r in opening[-1].failure_reasons})
        for attempt in judged:
            failed.update(c.name for c in attempt.checks if not c.passed)
            stats = modes.setdefault(attempt.reference_mode or "image", ModeStats())
            stats.attempts += 1
            stats.passed += bool(attempt.passed)
            stats.extra_objects += any(
                c.name == "no_extra_objects" and not c.passed for c in attempt.checks
            )
            for check in attempt.checks:
                if check.name == "text_suspects":
                    rulings += sum(s.ruling == "text" for s in check.suspects)
        turned_down = rejected_passes(row)
        rejected += turned_down
        chosen = row.chosen
        if row.status == "approved" and chosen is not None:
            shown += turned_down + bool(chosen.passed)
            overrides += chosen.override is not None
            found = [s for c in chosen.checks if c.name == "text" for s in c.suspects]
            with_suspects += bool(found)
            suspects += len(found)
        else:
            shown += turned_down
    return BatchMetrics(
        run_id=state.run_id,
        profile=state.profile,
        generator=state.generator_model or "",
        inspector=state.inspector_model or "",
        rows=len(state.rows),
        statuses=dict(statuses),
        first_try_passed=first_ok,
        first_try_reframed=first_reframed,
        first_round_attempts=rounds,
        pipeline_skips=skips,
        recovered=recovered,
        skip_reasons=skip_reasons,
        failed_checks=failed,
        spent_usd=state.spent_usd,
        active_seconds=_active_seconds(state),
        passed_shown=shown,
        rejected_by_person=rejected,
        overrides=overrides,
        approved_with_suspects=with_suspects,
        suspects_on_approved=suspects,
        text_rulings=rulings,
        modes=modes,
    )
