"""Run state: saved after every change, so a stopped or crashed run resumes without paying twice.

A row's attempts are recorded as soon as each image is paid for, before it is checked. On
resume, an attempt with an image but no verdict is checked again rather than regenerated.
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Literal

from pydantic import BaseModel, Field

STATE_VERSION = 1

# How the reference reaches the image model: as an input image, or as its style card in words.
ReferenceMode = Literal["image", "card"]
RowStatus = Literal["pending", "in_progress", "needs_review", "approved", "skipped"]
RunStatus = Literal["created", "running", "paused", "stopped", "cost_capped", "completed"]

# Rows in these states need no more generation work.
FINISHED: frozenset[str] = frozenset({"needs_review", "approved", "skipped"})

# Allowed row status changes. Only a person approves (needs_review -> approved), and a
# person may send any finished row back for another attempt.
TRANSITIONS: dict[str, frozenset[str]] = {
    "pending": frozenset({"in_progress", "skipped"}),
    "in_progress": frozenset({"in_progress", "needs_review", "skipped", "pending"}),
    "needs_review": frozenset({"approved", "skipped", "pending"}),
    "approved": frozenset({"pending", "skipped"}),
    # skipped -> needs_review: a skipped row's saved image was reframed and passed.
    # skipped -> approved: a person overrode the inspector on one of its attempts.
    "skipped": frozenset({"pending", "needs_review", "approved"}),
}


def utcnow() -> datetime:
    return datetime.now(UTC)


class TextSuspect(BaseModel):
    """A weak OCR hit: not enough to fail an image, so the inspector rules on it."""

    id: int = Field(ge=1)
    text: str
    confidence: float
    box: tuple[int, int, int, int] = Field(description="left, top, right, bottom in pixels")
    ruling: Literal["text", "not_text"] | None = None  # the inspector's, once it has ruled
    ruling_detail: str = ""


class CheckResult(BaseModel):
    """The outcome of one check (code or inspector) on one attempt."""

    name: str
    passed: bool
    detail: str = ""
    source: Literal["code", "inspector"] = "code"
    applicable: bool = True  # False when the check had nothing to judge (it then passes)
    suspects: list[TextSuspect] = Field(default_factory=list)  # the text check only


class ReframeRecord(BaseModel):
    """An attempt's image was shrunk and re-centred in code; the paid original is kept."""

    # repair: the image failed only on framing; normalize: it passed, but its subject was
    # larger than the batch's target size.
    reason: Literal["repair", "normalize"] = "repair"
    original_file: str = Field(description="The image as generated, relative to the run")
    original_sha256: str
    scale: float = Field(gt=0, le=1)
    fill_before: float
    fill_after: float
    checks_before: list[CheckResult] = Field(default_factory=list)  # code checks, original
    created_at: datetime = Field(default_factory=utcnow)

    def as_check(self) -> CheckResult:
        """The reframing as a (passed) entry in the attempt's check results."""
        return CheckResult(
            name="reframe",
            passed=True,
            detail=(
                f"{'normalized' if self.reason == 'normalize' else 'reframed'}: "
                f"scale {self.scale:.2f}, fill {self.fill_before:.0%} -> "
                f"{self.fill_after:.0%}; original {self.original_file}"
            ),
        )


class Override(BaseModel):
    """A person approved this attempt although the inspector failed it."""

    reason: str = Field(min_length=1)
    findings: list[str] = Field(description="The inspector findings overridden")
    created_at: datetime = Field(default_factory=utcnow)


class Attempt(BaseModel):
    """One paid generation for a row. `passed` stays None until every check has run."""

    index: int = Field(ge=1)
    image_file: str | None = Field(default=None, description="Relative to the run folder")
    image_sha256: str | None = None
    cost_usd: float = Field(default=0.0, ge=0, description="The image")
    reference_mode: ReferenceMode | None = None  # how the reference was sent (None: image)
    inspection_cost_usd: float = Field(default=0.0, ge=0)
    # Inspector calls behind `inspection_cost_usd` (a normalized copy adds one); None in
    # states saved before calls were counted.
    inspections: int | None = Field(default=None, ge=0)
    checks: list[CheckResult] = Field(default_factory=list)
    passed: bool | None = None
    error: str | None = None
    # Set when the image was reframed; `image_file` and `image_sha256` then name the
    # reframed image, and the record names the original.
    reframe: ReframeRecord | None = None
    # Whether a failed, un-reframed image could have been reframed (None: not assessed).
    reframable: bool | None = None
    override: Override | None = None  # set when a person approved it over the inspector
    created_at: datetime = Field(default_factory=utcnow)

    @property
    def awaiting_checks(self) -> bool:
        """An image was paid for and saved, but no verdict was recorded."""
        return self.image_file is not None and self.passed is None and self.error is None

    def add_inspection(self, cost_usd: float) -> None:
        """Count one inspector call and its cost."""
        if self.inspections is None:  # an older state: one call if anything was spent
            self.inspections = 1 if self.inspection_cost_usd > 0 else 0
        self.inspection_cost_usd += cost_usd
        self.inspections += 1

    @property
    def failure_reasons(self) -> list[str]:
        reasons = [
            f"{c.name}: {c.detail}" if c.detail else c.name for c in self.checks if not c.passed
        ]
        return [*reasons, self.error] if self.error else reasons


class RowState(BaseModel):
    """Progress of one CSV row through generation, checks and review."""

    no: int
    folder: str
    file_name: str
    reference: str = ""  # the row's own reference image ("": its folder's)
    status: RowStatus = "pending"
    attempts: list[Attempt] = Field(default_factory=list)
    # Attempts made before a person last asked for a regeneration; they don't count
    # against the regeneration limit of the current round.
    attempt_base: int = Field(default=0, ge=0)
    skip_reason: str | None = None
    # The attempt a person chose over the inspector (see `Override`); None: the latest pass.
    chosen_index: int | None = None
    # Set when a person sends the row back with a reference mode; None: the run's mode.
    reference_mode: ReferenceMode | None = None
    updated_at: datetime = Field(default_factory=utcnow)

    @property
    def target(self) -> str:
        return f"{self.folder}/{self.file_name}"

    @property
    def finished(self) -> bool:
        return self.status in FINISHED

    @property
    def image_cost_usd(self) -> float:
        return sum(a.cost_usd for a in self.attempts)

    @property
    def inspection_cost_usd(self) -> float:
        return sum(a.inspection_cost_usd for a in self.attempts)

    @property
    def cost_usd(self) -> float:
        """Images and inspections for this row (its share of style analysis not included)."""
        return self.image_cost_usd + self.inspection_cost_usd

    @property
    def round_attempts(self) -> int:
        """Attempts made since the row was last sent back for regeneration."""
        return len(self.attempts) - self.attempt_base

    @property
    def chosen(self) -> Attempt | None:
        """The image offered for review and export: the attempt a person chose over the
        inspector, else the latest attempt that passed."""
        if self.chosen_index is not None:
            return self.attempts[self.chosen_index - 1]
        return next((a for a in reversed(self.attempts) if a.passed), None)

    @property
    def log_line(self) -> str:
        """The run-log line for this row: `<no> — <target>` or `<no> — SKIPPED (<reason>)`."""
        if self.status == "skipped":
            return f"{self.no} — SKIPPED ({self.skip_reason or 'no reason recorded'})"
        return f"{self.no} — {self.target}"


class RunState(BaseModel):
    """Everything needed to resume a run, saved as `state.json` in the run folder."""

    version: int = STATE_VERSION
    run_id: str
    job_name: str
    profile: str
    status: RunStatus = "created"
    max_cost_usd: float = Field(gt=0)
    csv_sha256: str
    created_at: datetime = Field(default_factory=utcnow)
    updated_at: datetime = Field(default_factory=utcnow)
    rows: list[RowState]
    source_csv: str | None = Field(default=None, description="The CSV the run was made from")
    generator_model: str | None = None
    inspector_model: str | None = None
    image_size: str | None = None
    # Style analysis per folder, paid once per reference (nothing when the card was cached).
    analysis_cost_usd: dict[str, float] = Field(default_factory=dict)
    # Spending recorded nowhere else, across every session of this run: chiefly images
    # billed but returned unusable.
    other_cost_usd: float = Field(default=0.0, ge=0)

    @property
    def image_cost_usd(self) -> float:
        """Every paid image, including ones a crash interrupted before they were checked."""
        return sum(row.image_cost_usd for row in self.rows)

    @property
    def inspection_cost_usd(self) -> float:
        return sum(row.inspection_cost_usd for row in self.rows)

    @property
    def spent_usd(self) -> float:
        """Everything this run has paid for."""
        return (
            self.image_cost_usd
            + self.inspection_cost_usd
            + sum(self.analysis_cost_usd.values())
            + self.other_cost_usd
        )

    def analysis_share(self, row: RowState) -> float:
        """The row's share of its folder's style analysis, split evenly over the folder's rows."""
        total = self.analysis_cost_usd.get(row.folder, 0.0)
        siblings = sum(1 for r in self.rows if r.folder == row.folder)
        return total / siblings if siblings else 0.0

    def row(self, no: int) -> RowState:
        for row in self.rows:
            if row.no == no:
                return row
        raise KeyError(f"Row {no} is not part of run {self.run_id}")

    def unfinished(self) -> list[RowState]:
        """Rows that still need generation work, in ascending `no`."""
        return [row for row in self.rows if not row.finished]

    def next_unfinished(self) -> RowState | None:
        pending = self.unfinished()
        return pending[0] if pending else None

    def counts(self) -> dict[str, int]:
        found: dict[str, int] = {}
        for row in self.rows:
            found[row.status] = found.get(row.status, 0) + 1
        return found
