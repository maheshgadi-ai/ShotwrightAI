"""The prompt CSV: one row per image, and the problems validation can report."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class PromptRow(BaseModel):
    """One CSV row. `prompt` is kept exactly as written: it is sent word for word."""

    model_config = ConfigDict(frozen=True)

    no: int
    folder: str
    file_name: str
    prompt: str
    done: bool = False
    # This row's own reference image, relative to the job's `reference_dir` ("": the folder's).
    reference: str = ""
    line: int = Field(ge=1, description="Line in the CSV file, for messages")

    @property
    def target(self) -> str:
        """`folder/file_name`, as shown in the run log."""
        return f"{self.folder}/{self.file_name}"

    @property
    def style_key(self) -> str:
        """Which style card applies: the folder's, or the row's own reference's. A folder
        name can't contain `/`, so the two never collide."""
        return f"row/{self.reference}" if self.reference else self.folder


class PromptCsv(BaseModel):
    """A parsed prompt CSV, with everything needed to write it back with `done` filled in."""

    fieldnames: list[str]
    rows: list[PromptRow]
    raw_rows: list[dict[str, str]] = Field(description="Every column of every row, unchanged")
    sha256: str


class ValidationIssue(BaseModel):
    """One problem found before any billed call."""

    severity: Literal["error", "warning"] = "error"
    code: str
    message: str
    row_no: int | None = None
    line: int | None = None

    def __str__(self) -> str:
        where = f"line {self.line}: " if self.line else ""
        return f"{self.severity.upper()} [{self.code}] {where}{self.message}"


class ValidationReport(BaseModel):
    """Every problem in a job, reported at once, and a summary of what would run."""

    issues: list[ValidationIssue] = Field(default_factory=list)
    row_count: int = 0
    done_count: int = 0
    rows_per_folder: dict[str, int] = Field(default_factory=dict)
    reference_count: int = 0  # distinct references the rows use: one style analysis each

    @property
    def errors(self) -> list[ValidationIssue]:
        return [i for i in self.issues if i.severity == "error"]

    @property
    def warnings(self) -> list[ValidationIssue]:
        return [i for i in self.issues if i.severity == "warning"]

    @property
    def ok(self) -> bool:
        """True when nothing blocks a run (warnings allowed)."""
        return not self.errors
