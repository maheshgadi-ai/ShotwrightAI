"""Normalize a finished run: shrink passing images whose subject is above the target size.

New runs do this before the inspector (`reframe.normalize_fill`). For a run made before,
each row awaiting review whose chosen image fills more than `target_fill + fill_band` is
shrunk with the same safety rules and checked again in full, free. Then (billed) the
inspector judges the shrunk copy, which replaces the original on its attempt only if it
passes. Rows a person approved, or approved over the inspector, are left alone.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from agentkit.llm import BudgetExceeded, LLMError

from shotwright.config import Settings
from shotwright.orchestrator.batch import run_rows
from shotwright.orchestrator.costs import CostLedger, session_budget
from shotwright.orchestrator.row_pipeline import RowPipeline, prepare_style_cards
from shotwright.orchestrator.session import STYLE_CARDS_DIR, ComponentFactory, build_components
from shotwright.schemas import JobConfig, PromptRow, ReframeSettings, RunState
from shotwright.tools.checks import TextDetector, run_checks
from shotwright.tools.paths import atomic_write
from shotwright.tools.reframe import ReframeOutcome, ReframePlan, reframe_image, save_reframed
from shotwright.tools.run_lock import RunLock
from shotwright.tools.run_log import write_run_log
from shotwright.tools.run_store import ATTEMPTS_DIR, RunStore
from shotwright.tools.style_cache import StyleCardCache


@dataclass(frozen=True)
class NormalizeCandidate:
    no: int
    index: int
    plan: ReframePlan
    failures: tuple[str, ...] = ()  # code checks the shrunk copy fails (then it isn't used)

    @property
    def ready(self) -> bool:
        return self.plan.ok and not self.failures


@dataclass
class NormalizeResult:
    candidates: list[NormalizeCandidate] = field(default_factory=list)
    normalized: list[int] = field(default_factory=list)
    problems: list[str] = field(default_factory=list)
    inspected: bool = False


def _settings(job: JobConfig) -> ReframeSettings:
    return job.reframe.model_copy(update={"enabled": True, "normalize_fill": True})


def _outcome(store: RunStore, job: JobConfig, no: int, index: int) -> ReframeOutcome:
    attempt = store.state.row(no).attempts[index - 1]
    data = (store.run_dir / str(attempt.image_file)).read_bytes()
    code = [c for c in attempt.checks if c.source == "code"]
    return reframe_image(data, code, job.checks, _settings(job), normalize=True)


def plan_normalize(
    store: RunStore, job: JobConfig, rows: dict[int, PromptRow], detector: TextDetector | None
) -> list[NormalizeCandidate]:
    """Every row awaiting review whose chosen image is above the band. Bills nothing."""
    found = []
    for row in store.state.rows:
        chosen = row.chosen
        if row.status != "needs_review" or chosen is None or chosen.override is not None:
            continue
        if chosen.reframe is not None and chosen.reframe.fill_after <= (
            job.reframe.target_fill + job.reframe.fill_band
        ):
            continue
        outcome = _outcome(store, job, row.no, chosen.index)
        if not outcome.plan.ok and "within the target band" in outcome.plan.reason:
            continue
        failures: tuple[str, ...] = ()
        if outcome.data is not None:
            after = run_checks(
                outcome.data,
                prompt=rows[row.no].prompt,
                size=job.image.pixels,
                settings=job.checks,
                detector=detector,
            )
            failures = tuple(c.name for c in after if not c.passed)
        found.append(NormalizeCandidate(row.no, chosen.index, outcome.plan, failures))
    return found


def normalize_run(
    run_dir: Path,
    *,
    settings: Settings,
    confirm: Callable[[list[NormalizeCandidate]], bool] = lambda _c: True,
    on_line: Callable[[str], None] = lambda _line: None,
    components: ComponentFactory | None = None,
    detector: TextDetector | None = None,
) -> NormalizeResult:
    """Plan, ask `confirm`, then inspect each shrunk copy and keep those that pass."""
    with RunLock(run_dir):
        store = RunStore.load(run_dir)
        store.repair()
        job = store.job()
        rows = {r.no: r for r in run_rows(store)}
        result = NormalizeResult(plan_normalize(store, job, rows, detector))
        ready = [c for c in result.candidates if c.ready]
        if not result.candidates or not confirm(result.candidates) or not ready:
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
                [rows[c.no] for c in ready],
                StyleCardCache(run_dir.parent / STYLE_CARDS_DIR),
                ledger,
            )
            pipe = RowPipeline(
                store=store,
                job=job,
                generator=parts.generator,
                inspector=parts.inspector,
                style_cards=cards,
                ledger=ledger,
                detector=detector or parts.detector,
            )
            for candidate in ready:
                if _normalize_one(pipe, store, job, rows[candidate.no], candidate, on_line):
                    result.normalized.append(candidate.no)
        except (BudgetExceeded, LLMError) as exc:
            result.problems.append(f"stopped: {exc}; run the command again to continue")
        finally:
            ledger.sync()
            write_run_log(run_dir, store.state, job)
        return result


def _normalize_one(
    pipe: RowPipeline,
    store: RunStore,
    job: JobConfig,
    row: PromptRow,
    candidate: NormalizeCandidate,
    on_line: Callable[[str], None],
) -> bool:
    outcome = _outcome(store, job, row.no, candidate.index)
    assert outcome.data is not None
    trial = store.run_dir / ATTEMPTS_DIR / f"{row.no}-{candidate.index}-normalized-trial.png"
    atomic_write(trial, outcome.data, root=store.run_dir)
    try:
        ok, results, cost = pipe.inspect(row, trial, pipe.check(row, outcome.data))
    finally:
        trial.unlink(missing_ok=True)
    pipe.ledger.attributed(cost)
    if not ok:

        def add_cost(state: RunState) -> None:
            state.row(row.no).attempts[candidate.index - 1].add_inspection(cost)

        store.edit(add_cost)
        failed = "; ".join(f"{c.name}: {c.detail}" for c in results if not c.passed)
        on_line(f"{row.no} — normalized copy failed, original kept: {failed}")
        return False
    before = store.state.row(row.no).attempts[candidate.index - 1].checks
    attempt = save_reframed(store, row.no, candidate.index, outcome, before, reason="normalize")
    assert attempt.reframe is not None
    store.record_verdict(
        row.no,
        candidate.index,
        [*results, attempt.reframe.as_check()],
        passed=True,
        inspection_cost_usd=cost,
    )
    on_line(f"{row.no} — {attempt.reframe.as_check().detail}")  # "normalized: scale …"
    return True
