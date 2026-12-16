"""A run folder and its saved state: created once, saved after every change, resumable.

Layout of a run folder:

    state.json         RunState, rewritten atomically after every change
    job.yaml           the job as it was when the run started (paths point inside the run)
    input.csv          the prompt CSV, byte for byte
    references/        one reference image per folder: <folder><ext>, and the rows' own
                       reference images under rows/
    attempts/          every paid image: <no>-<attempt>.<ext>, and any reframed version of
                       it beside it: <no>-<attempt>-reframed.png

The run keeps its own copies of the CSV, the references and the job settings, so a resumed
run is unaffected by later edits to the originals.
"""

from __future__ import annotations

import hashlib
import threading
from collections.abc import Callable
from pathlib import Path

from pydantic import ValidationError

from shotwright.schemas import (
    STATE_VERSION,
    TRANSITIONS,
    Attempt,
    CheckResult,
    JobConfig,
    PromptCsv,
    PromptRow,
    ReferenceMode,
    RowState,
    RowStatus,
    RunState,
    RunStatus,
)
from shotwright.schemas.run_state import utcnow
from shotwright.tools.jobs import load_job
from shotwright.tools.paths import atomic_write
from shotwright.tools.run_inputs import snapshot_inputs

STATE_FILE = "state.json"
JOB_FILE = "job.yaml"
CSV_FILE = "input.csv"
ATTEMPTS_DIR = "attempts"


class RunStateError(RuntimeError):
    """A run folder is missing, damaged, or asked to make an invalid change."""


class RunStore:
    """Thread-safe access to one run's state; every change is saved before returning."""

    def __init__(self, run_dir: Path, state: RunState) -> None:
        self.run_dir = run_dir
        self._state = state
        self._lock = threading.RLock()

    @classmethod
    def create(
        cls,
        run_dir: Path,
        job: JobConfig,
        csv: PromptCsv,
        rows: list[PromptRow],
        *,
        profile: str,
        generator_model: str | None = None,
        inspector_model: str | None = None,
    ) -> RunStore:
        """Start a run in an empty folder with the selected `rows` (taken in ascending `no`).

        Raises:
            RunStateError: If the folder isn't empty, or `rows` is empty or has duplicates.
        """
        if any(run_dir.iterdir()):
            raise RunStateError(f"Run folder is not empty: {run_dir}")
        nos = [row.no for row in rows]
        if not rows or len(set(nos)) != len(nos):
            raise RunStateError("A run needs at least one row and unique row numbers")
        snapshot_inputs(run_dir, job, rows, csv_name=CSV_FILE, job_name=JOB_FILE)
        state = RunState(
            run_id=run_dir.name,
            job_name=job.name,
            profile=profile,
            max_cost_usd=job.generation.max_cost_usd,
            csv_sha256=csv.sha256,
            source_csv=str(job.csv),
            generator_model=generator_model,
            inspector_model=inspector_model,
            image_size=job.image.size,
            rows=[
                RowState(
                    no=row.no, folder=row.folder, file_name=row.file_name, reference=row.reference
                )
                for row in sorted(rows, key=lambda r: r.no)
            ],
        )
        store = cls(run_dir, state)
        store._save()
        return store

    @classmethod
    def load(cls, run_dir: Path) -> RunStore:
        """Open an existing run, checking its state file and its copy of the CSV.

        Raises:
            RunStateError: If the state is missing, unreadable, from another version, or
                the run's CSV copy no longer matches the one the run started with.
        """
        path = run_dir / STATE_FILE
        try:
            state = RunState.model_validate_json(path.read_bytes())
        except FileNotFoundError as exc:
            raise RunStateError(f"Not a run folder (no {STATE_FILE}): {run_dir}") from exc
        except ValidationError as exc:
            raise RunStateError(f"Damaged {STATE_FILE} in {run_dir}: {exc}") from exc
        if state.version != STATE_VERSION:
            raise RunStateError(f"Run state version {state.version} is not supported")
        csv_copy = run_dir / CSV_FILE
        if not csv_copy.is_file():
            raise RunStateError(f"The run's {CSV_FILE} is missing from {run_dir}")
        if hashlib.sha256(csv_copy.read_bytes()).hexdigest() != state.csv_sha256:
            raise RunStateError(f"The run's {CSV_FILE} was changed after the run started")
        return cls(run_dir, state)

    def repair(self) -> int:
        """Mark attempts whose image never reached disk (the process stopped between saving
        the state and the image) as lost; return how many. Their cost stays counted and the
        row moves on. Call it only while holding the run's lock: another process may be
        between those two steps right now."""
        changed = 0
        for row in self._state.rows:
            for attempt in row.attempts:
                if (
                    attempt.awaiting_checks
                    and not (self.run_dir / str(attempt.image_file)).is_file()
                ):
                    attempt.image_file = None
                    attempt.error = "image lost: the run stopped before it was saved"
                    changed += 1
        if changed:
            self._save()
        return changed

    def job(self) -> JobConfig:
        """The job settings as they were when the run started."""
        return load_job(self.run_dir / JOB_FILE)

    @property
    def state(self) -> RunState:
        """A copy of the current state (changes go through the store's methods)."""
        with self._lock:
            return self._state.model_copy(deep=True)

    def attempts_left(self, no: int, max_regenerations: int) -> int:
        """Paid attempts this row may still make in its current round: 1 + regenerations,
        minus those made since a person last sent it back."""
        with self._lock:
            return max(0, 1 + max_regenerations - self._state.row(no).round_attempts)

    def set_run_status(self, status: RunStatus) -> None:
        with self._lock:
            self._state.status = status
            self._save()

    def set_row_status(self, no: int, status: RowStatus, *, reason: str | None = None) -> RowState:
        """Move a row to `status`; `reason` is required for `skipped`.

        Raises:
            RunStateError: If the change isn't allowed from the row's current status.
        """
        with self._lock:
            row = self._state.row(no)
            if status not in TRANSITIONS[row.status]:
                raise RunStateError(f"Row {no}: cannot go from {row.status} to {status}")
            if status == "skipped" and not reason:
                raise RunStateError(f"Row {no}: a skipped row needs a reason")
            if status == "pending" and row.finished:  # a person asked for a regeneration
                row.attempt_base, row.chosen_index = len(row.attempts), None
            row.status = status
            row.skip_reason = reason if status == "skipped" else None
            row.updated_at = utcnow()
            self._save()
            return row.model_copy(deep=True)

    def record_image(
        self,
        no: int,
        data: bytes,
        *,
        extension: str,
        cost_usd: float,
        reference_mode: ReferenceMode = "image",
    ) -> Attempt:
        """Record a paid image and its cost as a new attempt, then save the image.

        The state is saved first, so the cost is never lost: if the process stops before
        the image is written, `repair` marks the attempt as lost on the next session.
        """
        with self._lock:
            row = self._state.row(no)
            index = len(row.attempts) + 1
            rel = f"{ATTEMPTS_DIR}/{no}-{index}.{extension.lstrip('.').lower()}"
            attempt = Attempt(
                index=index,
                image_file=rel,
                image_sha256=hashlib.sha256(data).hexdigest(),
                cost_usd=cost_usd,
                reference_mode=reference_mode,
            )
            saved = self._append(row, attempt)
            atomic_write(self.run_dir / rel, data, root=self.run_dir)
            return saved

    def edit(self, change: Callable[[RunState], None]) -> None:
        """Apply `change` to the state in place and save once (rules kept elsewhere)."""
        with self._lock:
            change(self._state)
            self._save()

    def attempt(self, no: int, index: int) -> Attempt:
        with self._lock:
            return self._state.row(no).attempts[index - 1].model_copy(deep=True)

    def record_failed_call(self, no: int, *, error: str, cost_usd: float = 0.0) -> Attempt:
        """Record a generation call that produced no image (any cost it incurred counts)."""
        with self._lock:
            row = self._state.row(no)
            attempt = Attempt(index=len(row.attempts) + 1, cost_usd=cost_usd, error=error)
            return self._append(row, attempt)

    def record_verdict(
        self,
        no: int,
        index: int,
        checks: list[CheckResult],
        *,
        passed: bool,
        inspection_cost_usd: float = 0.0,
        reframable: bool | None = None,
    ) -> Attempt:
        """Store the check results, final verdict and inspection cost for one attempt."""
        with self._lock:
            row = self._state.row(no)
            attempt = row.attempts[index - 1]
            attempt.checks = list(checks)
            attempt.passed = passed
            if reframable is not None:
                attempt.reframable = reframable
            if inspection_cost_usd > 0:
                attempt.add_inspection(inspection_cost_usd)
            row.updated_at = utcnow()
            self._save()
            return attempt.model_copy(deep=True)

    def set_max_cost(self, max_cost_usd: float) -> None:
        """Change the run's cost cap (it covers every session, including earlier ones)."""
        if max_cost_usd <= 0:
            raise RunStateError("The cost cap must be positive")
        with self._lock:
            self._state.max_cost_usd = max_cost_usd
            self._save()

    def record_analysis(self, folder: str, cost_usd: float) -> None:
        """Add a style analysis's cost to its folder (nothing to add for a cached card)."""
        if cost_usd <= 0:
            return
        with self._lock:
            costs = self._state.analysis_cost_usd
            costs[folder] = costs.get(folder, 0.0) + cost_usd
            self._save()

    def set_other_cost(self, cost_usd: float) -> None:
        """Record spending not tied to an attempt (vision calls, unusable images)."""
        with self._lock:
            if cost_usd != self._state.other_cost_usd:
                self._state.other_cost_usd = cost_usd
                self._save()

    def _append(self, row: RowState, attempt: Attempt) -> Attempt:
        row.attempts.append(attempt)
        row.updated_at = utcnow()
        self._save()
        return attempt.model_copy(deep=True)

    def _save(self) -> None:
        self._state.updated_at = utcnow()
        data = self._state.model_dump_json(indent=2).encode("utf-8")
        atomic_write(self.run_dir / STATE_FILE, data, root=self.run_dir)
