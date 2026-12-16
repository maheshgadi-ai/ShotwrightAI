"""Recover skipped rows by reframing the images they already paid for.

No image is generated. Each skipped row's saved attempts are reframed in code (where that is
all they need) and checked again in full, free; only those that then pass every code check
go to the inspector, best first (the least shrinking), until one passes. A row that passes
goes to review. Assessing also records, for every failed attempt of the run, whether it
could have been reframed, so later estimates can count it.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from agentkit.llm import BudgetExceeded, LLMError

from shotwright.config import Settings
from shotwright.orchestrator.batch import run_rows
from shotwright.orchestrator.costs import CostLedger, session_budget
from shotwright.orchestrator.row_pipeline import (
    SKIP_REASON_LIMIT,
    RowPipeline,
    prepare_style_cards,
)
from shotwright.orchestrator.session import STYLE_CARDS_DIR, ComponentFactory, build_components
from shotwright.schemas import Attempt, JobConfig, PromptRow, RunState
from shotwright.tools.checks import TextDetector, decode, run_checks
from shotwright.tools.reframe import ReframePlan, plan_reframe, reframe_image
from shotwright.tools.run_lock import RunLock
from shotwright.tools.run_log import write_run_log
from shotwright.tools.run_store import RunStore
from shotwright.tools.style_cache import StyleCardCache


@dataclass(frozen=True)
class Candidate:
    """One saved attempt of a skipped row, reframed in memory and checked."""

    no: int
    index: int
    plan: ReframePlan
    failures: tuple[str, ...] = ()  # code checks the reframed image still fails
    resumed: bool = False  # reframed earlier, but its verdict was never saved

    @property
    def ready(self) -> bool:
        """Reframed and passing every code check: worth an inspection."""
        return self.plan.ok and not self.failures


@dataclass
class RecoveryPlan:
    rows: dict[int, list[Candidate]] = field(default_factory=dict)  # skipped rows
    per_inspection: float = 0.0

    def ready(self, no: int) -> list[Candidate]:
        return [c for c in self.rows.get(no, []) if c.ready]

    @property
    def recoverable(self) -> list[int]:
        """Skipped rows with at least one attempt ready for the inspector."""
        return [no for no in self.rows if self.ready(no)]

    @property
    def cost_range(self) -> tuple[float, float]:
        """Inspections if each row's first try passes, and if every try is needed."""
        tries = sum(len(self.ready(no)) for no in self.rows)
        return len(self.recoverable) * self.per_inspection, tries * self.per_inspection


@dataclass
class RecoveryResult:
    plan: RecoveryPlan
    recovered: list[int] = field(default_factory=list)
    problems: list[str] = field(default_factory=list)
    inspected: bool = False


def _unjudged_reframe(attempt: Attempt) -> bool:
    return attempt.reframe is not None and all(c.name != "reframe" for c in attempt.checks)


def assess(
    store: RunStore,
    job: JobConfig,
    rows: dict[int, PromptRow],
    nos: set[int] | None = None,
    detector: TextDetector | None = None,
) -> RecoveryPlan:
    """Plan the recovery of skipped rows (all, or those in `nos`). Bills nothing."""
    settings = job.reframe.model_copy(update={"enabled": True})
    plan, flags = RecoveryPlan(), {}  # (no, index) -> could it be reframed
    for row in store.state.rows:
        skipped = row.status == "skipped" and (nos is None or row.no in nos)
        found: list[Candidate] = []
        for attempt in row.attempts:
            if attempt.passed is not False or attempt.image_file is None:
                continue
            data = (store.run_dir / attempt.image_file).read_bytes()
            if _unjudged_reframe(attempt) and skipped:
                assert attempt.reframe is not None
                results = _checks(rows[row.no], data, job, detector)
                failed = tuple(c.name for c in results if not c.passed)
                p = ReframePlan(True, "reframed earlier", attempt.reframe.scale)
                found.append(Candidate(row.no, attempt.index, p, failed, resumed=True))
                continue
            if attempt.reframe is not None or attempt.inspection_cost_usd > 0:
                continue  # already reframed, or code passed and the inspector failed it
            if not skipped:
                if attempt.reframable is None:
                    pixels, _ = decode(data)
                    ok = (
                        pixels is not None
                        and plan_reframe(pixels, attempt.checks, job.checks, settings).ok
                    )
                    flags[(row.no, attempt.index)] = ok
                continue
            outcome = reframe_image(data, attempt.checks, job.checks, settings)
            flags[(row.no, attempt.index)] = outcome.plan.ok
            failed: tuple[str, ...] = ()
            if outcome.data is not None:
                after = _checks(rows[row.no], outcome.data, job, detector)
                failed = tuple(c.name for c in after if not c.passed)
            found.append(Candidate(row.no, attempt.index, outcome.plan, failed))
        if skipped:
            # Least shrinking first: it keeps the most detail.
            plan.rows[row.no] = sorted(found, key=lambda c: (not c.ready, -c.plan.scale))
    if flags:
        store.edit(lambda state: _set_reframable(state, flags))
    plan.per_inspection = mean_inspection_cost(store)
    return plan


def _set_reframable(state: RunState, flags: dict[tuple[int, int], bool]) -> None:
    for (no, index), value in flags.items():
        state.row(no).attempts[index - 1].reframable = value


def _checks(row: PromptRow, data: bytes, job: JobConfig, detector: TextDetector | None):
    return run_checks(
        data, prompt=row.prompt, size=job.image.pixels, settings=job.checks, detector=detector
    )


def mean_inspection_cost(store: RunStore) -> float:
    """The run's mean cost per inspection so far (0 before the first)."""
    costs = [
        a.inspection_cost_usd
        for r in store.state.rows
        for a in r.attempts
        if a.inspection_cost_usd > 0
    ]
    return sum(costs) / len(costs) if costs else 0.0


def recover_run(
    run_dir: Path,
    *,
    settings: Settings,
    nos: set[int] | None = None,
    confirm: Callable[[RecoveryPlan], bool] = lambda _plan: True,
    on_line: Callable[[str], None] = lambda _line: None,
    components: ComponentFactory | None = None,
    detector: TextDetector | None = None,
) -> RecoveryResult:
    """Assess, ask `confirm`, then inspect ready attempts until each row has one that
    passes. Raises `RunLocked` if another process holds the run."""
    with RunLock(run_dir):
        store = RunStore.load(run_dir)
        store.repair()
        job = store.job()
        rows = {r.no: r for r in run_rows(store)}
        plan = assess(store, job, rows, nos, detector)
        result = RecoveryResult(plan)
        if not plan.recoverable or not confirm(plan):
            return result
        budget = session_budget(store.state)
        if budget <= 0:
            result.problems.append("the cost cap is already spent; raise it with --max-cost")
            return result
        parts = (components or build_components)(settings, store.state.profile, job, budget)
        ledger = CostLedger(store, parts.usage)
        result.inspected = True
        try:
            cards = prepare_style_cards(
                parts.analyst,
                store,
                job,
                [rows[no] for no in plan.recoverable],
                StyleCardCache(run_dir.parent / STYLE_CARDS_DIR),
                ledger,
            )
            pipe = RowPipeline(
                store=store,
                job=job.model_copy(
                    update={"reframe": job.reframe.model_copy(update={"enabled": True})}
                ),
                generator=parts.generator,
                inspector=parts.inspector,
                style_cards=cards,
                ledger=ledger,
                detector=detector or parts.detector,
            )
            for no in plan.recoverable:
                if _recover_row(pipe, store, rows[no], plan.ready(no), on_line):
                    result.recovered.append(no)
        except (BudgetExceeded, LLMError) as exc:
            result.problems.append(f"stopped: {exc}; run the command again to continue")
        finally:
            ledger.sync()
            write_run_log(run_dir, store.state, job)
        return result


def _recover_row(
    pipe: RowPipeline,
    store: RunStore,
    row: PromptRow,
    ready: list[Candidate],
    on_line: Callable[[str], None],
) -> bool:
    for candidate in ready:
        attempt = store.attempt(row.no, candidate.index)
        if candidate.resumed:
            assert attempt.reframe is not None
            data = (store.run_dir / str(attempt.image_file)).read_bytes()
            results = pipe.check(row, data)
            ok = pipe.finish(row, attempt, [*results, attempt.reframe.as_check()])
        else:
            data = (store.run_dir / str(attempt.image_file)).read_bytes()
            outcome = reframe_image(data, attempt.checks, pipe.job.checks, pipe.job.reframe)
            ok = outcome.data is not None and pipe.reframed(row, attempt, outcome, attempt.checks)
        judged = store.attempt(row.no, candidate.index)
        if ok:
            store.set_row_status(row.no, "needs_review")
            on_line(f"{row.no} — {judged.image_file}: passed; needs review")
            return True
        reasons = "; ".join(judged.failure_reasons) or "failed"
        on_line(f"{row.no} — attempt {candidate.index} reframed, failed: {reasons}")
    if ready:  # still skipped: give the reason the reframed images failed for
        last = store.attempt(row.no, ready[-1].index)
        why = f"reframed, still failed; last: {'; '.join(last.failure_reasons) or 'unknown'}"

        def reason(state: RunState) -> None:
            state.row(row.no).skip_reason = why[:SKIP_REASON_LIMIT]

        store.edit(reason)
    return False


__all__ = [
    "Candidate",
    "RecoveryPlan",
    "RecoveryResult",
    "assess",
    "mean_inspection_cost",
    "recover_run",
]
