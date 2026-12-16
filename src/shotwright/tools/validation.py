"""Validate a job before any billed call, reporting every problem at once."""

from __future__ import annotations

from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image, UnidentifiedImageError

from shotwright.schemas import JobConfig, PromptCsv, PromptRow, ValidationIssue, ValidationReport
from shotwright.tools.csv_io import read_prompt_csv
from shotwright.tools.names import extension_format, file_name_problems, folder_problems

# Reference formats the image API accepts.
REFERENCE_FORMATS = frozenset({"JPEG", "PNG", "WEBP"})


def _row_issue(row: PromptRow, code: str, message: str) -> ValidationIssue:
    return ValidationIssue(code=code, message=message, row_no=row.no, line=row.line)


def reference_problem(path: Path) -> str | None:
    """Why a reference image can't be used (None when it can)."""
    if not path.is_file():
        return f"file not found: {path}"
    try:
        with Image.open(path) as image:
            kind = image.format
            image.verify()
    except (UnidentifiedImageError, OSError, SyntaxError) as exc:
        return f"not a readable image ({exc.__class__.__name__}): {path}"
    if kind not in REFERENCE_FORMATS:
        return f"format {kind} not supported; use JPEG, PNG or WebP: {path}"
    return None


def _row_issues(job: JobConfig, rows: list[PromptRow]) -> list[ValidationIssue]:
    issues: list[ValidationIssue] = []
    for row in rows:
        for problem in folder_problems(row.folder):
            issues.append(_row_issue(row, "unsafe_folder", f"folder {row.folder!r} {problem}"))
        for problem in file_name_problems(row.file_name):
            issues.append(
                _row_issue(row, "unsafe_file_name", f"file_name {row.file_name!r} {problem}")
            )
        if not row.prompt.strip():
            issues.append(_row_issue(row, "empty_prompt", f"row {row.no} has an empty prompt"))
        fmt = job.output.format
        if fmt != "auto" and extension_format(row.file_name) not in (None, fmt):
            issues.append(
                _row_issue(
                    row,
                    "format_mismatch",
                    f"file_name {row.file_name!r} does not match output format {fmt}",
                )
            )
    return issues


def _duplicate_issues(rows: list[PromptRow]) -> list[ValidationIssue]:
    issues: list[ValidationIssue] = []
    counts = Counter(row.no for row in rows)
    for row in rows:
        if counts[row.no] > 1:
            issues.append(_row_issue(row, "duplicate_no", f"no {row.no} is used more than once"))
    # Case-insensitive: on macOS and Windows, Apples.jpg and apples.jpg are the same file.
    targets: dict[tuple[str, str], list[PromptRow]] = defaultdict(list)
    for row in rows:
        targets[(row.folder.casefold(), row.file_name.casefold())].append(row)
    for group in targets.values():
        if len(group) > 1:
            nos = ", ".join(str(r.no) for r in group)
            for row in group:
                issues.append(
                    _row_issue(
                        row,
                        "duplicate_target",
                        f"{row.target} is written by more than one row (rows {nos})",
                    )
                )
    return issues


def _reference_issues(job: JobConfig, rows: list[PromptRow] | None) -> list[ValidationIssue]:
    """Reference files are always checked; coverage only when the CSV was read (`rows`)."""
    issues: list[ValidationIssue] = []
    used = {row.folder for row in rows} if rows is not None else set(job.references)
    for folder in sorted(used - set(job.references)):
        count = sum(1 for row in rows or [] if row.folder == folder)
        issues.append(
            ValidationIssue(
                code="missing_reference",
                message=f"folder {folder!r} ({count} rows) has no reference image in job.yaml",
            )
        )
    for folder, path in sorted(job.references.items()):
        for problem in folder_problems(folder):
            issues.append(
                ValidationIssue(
                    code="unsafe_folder", message=f"reference folder {folder!r} {problem}"
                )
            )
        problem = reference_problem(path)
        if problem:
            issues.append(
                ValidationIssue(
                    code="bad_reference", message=f"reference for {folder!r}: {problem}"
                )
            )
        if folder not in used:
            issues.append(
                ValidationIssue(
                    severity="warning",
                    code="unused_reference",
                    message=f"reference for {folder!r} is not used by any row",
                )
            )
    return issues


def _row_reference_problem(job: JobConfig, row: PromptRow) -> str | None:
    if job.reference_dir is None:
        return "needs reference_dir to be set in job.yaml"
    relative = Path(row.reference)
    root = job.reference_dir.resolve()
    if (
        relative.is_absolute()
        or ".." in relative.parts
        or not (root / relative).resolve().is_relative_to(root)
    ):
        return "must be a path inside reference_dir (no absolute paths or ..)"
    return reference_problem(root / relative)


def _row_reference_issues(job: JobConfig, rows: list[PromptRow]) -> list[ValidationIssue]:
    issues: list[ValidationIssue] = []
    for row in rows:
        if row.reference and (problem := _row_reference_problem(job, row)):
            message = f"reference {row.reference!r}: {problem}"
            issues.append(_row_issue(row, "bad_row_reference", message))
    return issues


def validate_job(job: JobConfig) -> tuple[ValidationReport, PromptCsv | None]:
    """Check the CSV and references against every rule; nothing is billed or written.

    Returns the report and the parsed CSV (None if it couldn't be read).
    """
    if not job.csv.is_file():
        issue = ValidationIssue(code="csv_missing", message=f"CSV not found: {job.csv}")
        return ValidationReport(issues=[issue, *_reference_issues(job, None)]), None
    parsed, issues = read_prompt_csv(job.csv, job.columns)
    rows = parsed.rows if parsed else []
    if parsed is not None and not rows:
        issues.append(ValidationIssue(code="csv_empty", message="the CSV has no data rows"))
    issues += _row_issues(job, rows)
    issues += _duplicate_issues(rows)
    issues += _reference_issues(job, rows if parsed else None)
    issues += _row_reference_issues(job, rows)
    if rows and all(row.done for row in rows):
        issues.append(
            ValidationIssue(
                severity="warning",
                code="all_done",
                message="every row is already marked done; nothing would run",
            )
        )
    issues.sort(key=lambda i: (i.line is None, i.line or 0))
    report = ValidationReport(
        issues=issues,
        row_count=len(rows),
        done_count=sum(1 for row in rows if row.done),
        rows_per_folder=dict(Counter(row.folder for row in rows)),
        reference_count=len({row.style_key for row in rows}),
    )
    return report, parsed
