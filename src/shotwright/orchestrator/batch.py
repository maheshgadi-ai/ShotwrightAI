"""A batch session: every unfinished row, in ascending `no`, a few at a time.

- Workers take rows in order, `concurrency` at a time; the run log and progress lines are
  always emitted in row order, whatever order rows finish in.
- Transient provider errors are waited out (10 s, 30 s, 60 s, 120 s) without using an
  attempt; a row that still can't proceed is left for the next session.
- The cost cap is the run's cap minus everything earlier sessions spent. When it refuses a
  call, no new row starts; rows in flight finish what they can.
- `stop()` (or Ctrl-C) stops before the next paid call; everything done is kept.
- State is saved after every change, so any session can be resumed.
"""

from __future__ import annotations

import threading
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import TypeVar

from agentkit.llm import BudgetExceeded, LLMError, RunUsage

from shotwright.agents.generator import Generator
from shotwright.agents.inspector import Inspector
from shotwright.agents.style_analyst import StyleAnalyst
from shotwright.orchestrator.costs import CostLedger
from shotwright.orchestrator.retry import Backoff, is_transient
from shotwright.orchestrator.row_pipeline import RowPipeline, StopRequested, prepare_style_cards
from shotwright.schemas import PromptRow, RunStatus
from shotwright.tools.checks import TextDetector
from shotwright.tools.csv_io import read_prompt_csv
from shotwright.tools.run_log import write_run_log
from shotwright.tools.run_store import CSV_FILE, RunStateError, RunStore
from shotwright.tools.style_cache import StyleCardCache

T = TypeVar("T")


@dataclass
class Components:
    """The model-backed parts of a session, sharing one router's budget and usage."""

    generator: Generator
    inspector: Inspector
    analyst: StyleAnalyst
    usage: RunUsage
    detector: TextDetector | None = None


@dataclass
class BatchResult:
    status: RunStatus
    problems: list[str] = field(default_factory=list)


class BatchRunner:
    def __init__(
        self,
        store: RunStore,
        components: Components,
        *,
        cache_dir: Path,
        on_line: Callable[[str], None] = lambda _line: None,
        backoff: Backoff | None = None,
    ) -> None:
        self.store = store
        self.job = store.job()
        self.parts = components
        self.cache = StyleCardCache(cache_dir)
        self.on_line = on_line
        self.backoff = backoff or Backoff()
        self.ledger = CostLedger(store, components.usage)
        rows = run_rows(store)
        wanted = {row.no for row in store.state.unfinished()}
        self.rows = [r for r in rows if r.no in wanted]
        self._stop = threading.Event()
        self._capped = threading.Event()
        self._lock = threading.Lock()
        self._next = 0
        self._emitted = 0
        self._order = [r.no for r in rows]
        self.problems: list[str] = []

    def stop(self) -> None:
        """Stop before the next paid call."""
        self._stop.set()

    def run(self) -> BatchResult:
        self.store.set_run_status("running")
        try:
            pipeline = self._pipeline()
            if pipeline is not None:
                self._run_workers(pipeline)
        finally:
            self.ledger.sync()
            self._flush(final=True)
        status = self._final_status()
        self.store.set_run_status(status)
        write_run_log(self.store.run_dir, self.store.state, self.job)
        return BatchResult(status, list(self.problems))

    # ---- setup -----------------------------------------------------------------------

    def _pipeline(self) -> RowPipeline | None:
        try:
            cards = self._with_backoff(
                lambda: prepare_style_cards(
                    self.parts.analyst,
                    self.store,
                    self.job,
                    self.rows,
                    self.cache,
                    self.ledger,
                ),
                "style analysis",
            )
        except BudgetExceeded as exc:
            self._capped.set()
            self.problems.append(f"cost cap reached before style analysis: {exc}")
            return None
        except LLMError as exc:
            self.problems.append(f"style analysis failed: {exc}")
            return None
        return RowPipeline(
            store=self.store,
            job=self.job,
            generator=self.parts.generator,
            inspector=self.parts.inspector,
            style_cards=cards,
            ledger=self.ledger,
            detector=self.parts.detector,
            should_stop=lambda: self._stop.is_set() or self._capped.is_set(),
        )

    # ---- workers ---------------------------------------------------------------------

    def _run_workers(self, pipeline: RowPipeline) -> None:
        count = min(self.job.generation.concurrency, len(self.rows))
        workers = [
            threading.Thread(target=self._work, args=(pipeline,), name=f"row-worker-{i}")
            for i in range(count)
        ]
        for worker in workers:
            worker.start()
        try:
            for worker in workers:
                while worker.is_alive():
                    worker.join(0.2)
        except KeyboardInterrupt:
            self.stop()
            self.problems.append("stopped by the user")
            for worker in workers:
                worker.join()

    def _take(self) -> PromptRow | None:
        with self._lock:
            if self._stop.is_set() or self._capped.is_set() or self._next >= len(self.rows):
                return None
            row = self.rows[self._next]
            self._next += 1
            return row

    def _work(self, pipeline: RowPipeline) -> None:
        while (row := self._take()) is not None:
            try:
                self._with_backoff(lambda row=row: pipeline.process(row), f"row {row.no}")
            except StopRequested:
                continue
            except BudgetExceeded:
                self._capped.set()
                continue
            except LLMError as exc:
                with self._lock:
                    self.problems.append(f"row {row.no} left for the next session: {exc}")
                continue
            self._flush()

    def _with_backoff(self, call: Callable[[], T], what: str) -> T:
        tries = 0
        while True:
            try:
                return call()
            except BudgetExceeded:
                raise
            except LLMError as exc:
                if not is_transient(exc) or self._stop.is_set():
                    raise
                if not self.backoff.wait(tries):
                    raise
                tries += 1
                with self._lock:
                    self.problems.append(f"{what}: waiting after a transient error ({exc})")

    # ---- output ----------------------------------------------------------------------

    def _flush(self, *, final: bool = False) -> None:
        """Emit log lines for finished rows, in row order (gaps only at the end)."""
        with self._lock:
            state = self.store.state
            while self._emitted < len(self._order):
                no = self._order[self._emitted]
                row = state.row(no)
                if not row.finished:
                    if not final:
                        break
                    self._emitted += 1
                    continue
                self.on_line(row.log_line)
                self._emitted += 1

    def _final_status(self) -> RunStatus:
        state = self.store.state
        if not state.unfinished():
            return "completed"
        if self._capped.is_set():
            return "cost_capped"
        if self._stop.is_set():
            return "stopped"
        return "paused"


def run_rows(store: RunStore) -> list[PromptRow]:
    """The run's rows, from its own copy of the CSV, in ascending `no`."""
    job = store.job()
    parsed, _ = read_prompt_csv(store.run_dir / CSV_FILE, job.columns)
    if parsed is None:
        raise RunStateError(f"The run's {CSV_FILE} can't be read")
    selected = {row.no for row in store.state.rows}
    return sorted((r for r in parsed.rows if r.no in selected), key=lambda r: r.no)
