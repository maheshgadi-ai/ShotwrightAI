"""One row from prompt to verdict: generate, check, inspect, and regenerate on failure.

- Every attempt uses the same prompt and reference; a prompt is never rewritten.
- Code checks run first and always win: the inspector sees only images code passed. An
  image whose only fault is being framed too tightly is reframed in code (shrunk and
  centred; the paid original is kept) and checked again in full, within the same attempt.
  The one softening is the text check's weak hits (suspects): they don't fail an image, but
  the inspector must rule on each, and an image passes only if every one is ruled not text.
- An image is saved (with its cost) before it is checked, so a crash never pays twice:
  on resume, an attempt awaiting checks is checked again, not regenerated.
- A row gets 1 + `max_regenerations` paid attempts. Still failing, it is skipped with the
  last attempt's reasons, and the batch goes on.
- `BudgetExceeded`, transient provider errors and inspector errors stop the row where it is
  (status `in_progress`), to be finished by the batch's backoff or on resume. Only a
  generation that failed for good uses up an attempt.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from agentkit.llm import BudgetExceeded, LLMError

from shotwright.agents.generator import Generator
from shotwright.agents.inspector import Inspector
from shotwright.agents.style_analyst import StyleAnalyst
from shotwright.orchestrator.costs import CostLedger
from shotwright.orchestrator.retry import is_transient
from shotwright.schemas import (
    Attempt,
    CheckResult,
    InspectorInput,
    JobConfig,
    PromptRow,
    RowState,
    StyleCard,
)
from shotwright.tools.checks import TextDetector, passed, run_checks
from shotwright.tools.encode import image_extension
from shotwright.tools.reframe import ReframeOutcome, reframe_image, save_reframed
from shotwright.tools.run_store import RunStore
from shotwright.tools.style_cache import StyleCardCache
from shotwright.tools.verdicts import inspector_results, judge_counts, rule_on_suspects

SKIP_REASON_LIMIT = 300


class StopRequested(Exception):
    """The batch was asked to stop; the row stays where it is."""


@dataclass
class RowPipeline:
    store: RunStore
    job: JobConfig
    generator: Generator
    inspector: Inspector
    style_cards: dict[str, StyleCard]
    ledger: CostLedger
    detector: TextDetector | None = None
    should_stop: Callable[[], bool] = lambda: False

    def process(self, row: PromptRow) -> RowState:
        """Take a row to `needs_review` or `skipped`, and return its saved state."""
        state = self.store.state.row(row.no)
        if state.finished:
            return state
        if state.status == "pending":
            self.store.set_row_status(row.no, "in_progress")
        resumed = state.attempts[-1] if state.attempts else None
        if resumed is not None and resumed.awaiting_checks and self._judge(row, resumed):
            return self.store.set_row_status(row.no, "needs_review")
        limit = self.job.generation.max_regenerations
        while self.store.attempts_left(row.no, limit) > 0:
            if self.should_stop():
                raise StopRequested
            attempt = self._generate(row)
            if attempt is not None and self._judge(row, attempt):
                return self.store.set_row_status(row.no, "needs_review")
        return self.store.set_row_status(row.no, "skipped", reason=self._skip_reason(row.no))

    def _generate(self, row: PromptRow) -> Attempt | None:
        """One paid attempt, saved before any check. None if the call made no image."""
        reference = self.job.reference_for(row)
        mode = self.store.state.row(row.no).reference_mode or self.job.generation.reference_mode
        try:
            result = self.generator.generate(
                row.prompt, reference, mode=mode, style_card=self.style_cards.get(row.style_key)
            )
        except BudgetExceeded:
            self.ledger.sync()
            raise
        except LLMError as exc:
            if is_transient(exc):
                self.ledger.sync()
                raise
            self.store.record_failed_call(row.no, error=f"generation failed: {exc}")
            self.ledger.sync()
            return None
        attempt = self.store.record_image(
            row.no,
            result.data,
            extension=image_extension(result.data),
            cost_usd=result.cost_usd,
            reference_mode=mode,
        )
        self.ledger.attributed(result.cost_usd)
        self.ledger.sync()
        return attempt

    def _judge(self, row: PromptRow, attempt: Attempt) -> bool:
        """Code checks (reframing a too-tight image if that is all that's wrong), then the
        inspector if they all pass; save the verdict."""
        data = (self.store.run_dir / str(attempt.image_file)).read_bytes()
        results = self.check(row, data)
        if attempt.reframe is not None:  # resumed after reframing: `data` is the reframed image
            return self.finish(row, attempt, [*results, attempt.reframe.as_check()])
        if passed(results):
            attempt, results = self.normalized(row, attempt, data, results)
            return self.finish(row, attempt, results)
        outcome = reframe_image(data, results, self.job.checks, self.job.reframe)
        if outcome.data is None:
            return self.finish(row, attempt, results, reframable=outcome.plan.ok)
        return self.reframed(row, attempt, outcome, results)

    def reframed(
        self, row: PromptRow, attempt: Attempt, outcome: ReframeOutcome, before: list[CheckResult]
    ) -> bool:
        """Save a reframed image on its attempt, check it again in full, then finish."""
        attempt = save_reframed(self.store, row.no, attempt.index, outcome, before)
        assert attempt.reframe is not None
        results = self.check(row, outcome.data)
        return self.finish(row, attempt, [*results, attempt.reframe.as_check()])

    def normalized(
        self, row: PromptRow, attempt: Attempt, data: bytes, results: list[CheckResult]
    ) -> tuple[Attempt, list[CheckResult]]:
        """A passing image above the target size, shrunk to it (`normalize_fill`). Kept only
        if it still passes every code check; otherwise the original stands."""
        settings = self.job.reframe
        if not (settings.enabled and settings.normalize_fill):
            return attempt, results
        outcome = reframe_image(data, results, self.job.checks, settings, normalize=True)
        if outcome.data is None:
            return attempt, results
        after = self.check(row, outcome.data)
        if not passed(after):
            return attempt, results
        attempt = save_reframed(
            self.store, row.no, attempt.index, outcome, results, reason="normalize"
        )
        assert attempt.reframe is not None
        return attempt, [*after, attempt.reframe.as_check()]

    def check(self, row: PromptRow, data: bytes) -> list[CheckResult]:
        return run_checks(
            data,
            prompt=row.prompt,
            size=self.job.image.pixels,
            settings=self.job.checks,
            detector=self.detector,
        )

    def finish(
        self,
        row: PromptRow,
        attempt: Attempt,
        results: list[CheckResult],
        *,
        reframable: bool | None = None,
    ) -> bool:
        """The inspector, only if every code check passed; then save the verdict."""
        path = self.store.run_dir / str(attempt.image_file)
        ok, results, cost = self.inspect(row, path, results)
        self.store.record_verdict(
            row.no,
            attempt.index,
            results,
            passed=ok,
            inspection_cost_usd=cost,
            reframable=reframable,
        )
        self.ledger.attributed(cost)
        self.ledger.sync()
        return ok

    def inspect(
        self, row: PromptRow, path: Path, results: list[CheckResult]
    ) -> tuple[bool, list[CheckResult], float]:
        """(passed, every result, inspection cost) for an image at `path` whose code-check
        `results` are given; the inspector runs only if they all passed. Saves nothing."""
        results = list(results)
        ok = passed(results)
        cost = 0.0
        if ok:
            suspects = [s for c in results if c.name == "text" for s in c.suspects]
            try:
                inspection = self.inspector.run(
                    InspectorInput(
                        prompt=row.prompt,
                        style_card=self.style_cards[row.style_key],
                        style_instruction=self.job.style_instruction,
                        image_path=str(path),
                        text_suspects=suspects,
                    )
                )
            except BaseException:
                self.ledger.sync()
                raise
            results += inspector_results(inspection.verdict)
            counted = judge_counts(
                inspection.verdict.counts, row.prompt, self.job.checks.count_tolerance
            )
            results.append(counted)
            ok = inspection.verdict.passed and counted.passed
            if suspects:
                ruled = rule_on_suspects(suspects, inspection.verdict)
                results.append(ruled)
                ok = ok and ruled.passed
            cost = inspection.cost.cost_usd
        return ok, results, cost

    def _skip_reason(self, no: int) -> str:
        attempts = self.store.state.row(no).attempts
        reasons = attempts[-1].failure_reasons if attempts else []
        text = f"{len(attempts)} attempt(s) failed; last: " + "; ".join(reasons or ["unknown"])
        return text if len(text) <= SKIP_REASON_LIMIT else text[: SKIP_REASON_LIMIT - 1] + "…"


def prepare_style_cards(
    analyst: StyleAnalyst,
    store: RunStore,
    job: JobConfig,
    rows: list[PromptRow],
    cache: StyleCardCache,
    ledger: CostLedger,
) -> dict[str, StyleCard]:
    """A style card for each reference the `rows` use, by `PromptRow.style_key`; each
    analysis's cost goes to the folder of the first row using it (cached cards cost nothing)."""
    cards = {}
    try:
        first = {row.style_key: row for row in reversed(rows)}
        for key, row in sorted(first.items()):
            analysis = analyst.analyse(row.folder, job.reference_for(row), cache)
            store.record_analysis(row.folder, analysis.cost.cost_usd)
            ledger.attributed(analysis.cost.cost_usd)
            cards[key] = analysis.card
    finally:
        ledger.sync()
    return cards
