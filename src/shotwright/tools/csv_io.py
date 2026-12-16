"""Read the prompt CSV into rows, keeping every column and every prompt exactly as written."""

from __future__ import annotations

import csv
import hashlib
import io
from pathlib import Path

from shotwright.schemas import ColumnMap, PromptCsv, PromptRow, ValidationIssue

DONE_TRUE = frozenset({"1", "true", "yes", "y", "x", "done"})
DONE_FALSE = frozenset({"", "0", "false", "no", "n"})


def _issue(code: str, message: str, line: int | None = None, **kw: object) -> ValidationIssue:
    return ValidationIssue(code=code, message=message, line=line, **kw)  # type: ignore[arg-type]


def read_prompt_csv(
    path: Path, columns: ColumnMap | None = None
) -> tuple[PromptCsv | None, list[ValidationIssue]]:
    """Parse the CSV (UTF-8, with or without a BOM) and report structural problems.

    Returns the parsed CSV (None if it can't be read at all) and every problem found. Rows
    whose `no` isn't an integer, or whose field count is wrong, are reported and left out.
    Content rules (names, duplicates, prompts) are checked by `validate_job`.
    """
    columns = columns or ColumnMap()
    data = path.read_bytes()
    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        return None, [_issue("csv_encoding", f"{path.name} is not UTF-8: {exc.reason}")]

    reader = csv.reader(io.StringIO(text, newline=""), strict=True)
    try:
        records = [(reader.line_num, record) for record in reader]
    except csv.Error as exc:
        return None, [_issue("csv_syntax", f"CSV syntax error: {exc}", reader.line_num)]
    if not records or not any(cell.strip() for cell in records[0][1]):
        return None, [_issue("csv_empty", f"{path.name} has no header row")]

    fieldnames = records[0][1]
    issues = []
    seen: set[str] = set()
    for name in fieldnames:
        if name in seen:
            issues.append(_issue("csv_header", f"column {name!r} appears more than once", 1))
        seen.add(name)
    required = {
        "no": columns.no,
        "folder": columns.folder,
        "file_name": columns.file_name,
        "prompt": columns.prompt,
    }
    missing = [header for header in required.values() if header not in fieldnames]
    if missing:
        issues.append(
            _issue(
                "csv_columns",
                f"missing required column(s) {missing}; found {fieldnames}",
                1,
            )
        )
    if issues:
        return None, issues

    rows: list[PromptRow] = []
    raw_rows: list[dict[str, str]] = []
    for line, record in records[1:]:
        if not any(cell.strip() for cell in record):
            continue  # blank line
        if len(record) != len(fieldnames):
            issues.append(
                _issue(
                    "csv_fields",
                    f"row has {len(record)} fields; the header has {len(fieldnames)}",
                    line,
                )
            )
            continue
        raw = dict(zip(fieldnames, record, strict=True))
        try:
            no = int(raw[columns.no].strip())
        except ValueError:
            issues.append(_issue("bad_no", f"no {raw[columns.no]!r} is not an integer", line))
            continue
        done_value = raw.get(columns.done, "").strip().lower()
        if done_value not in DONE_TRUE | DONE_FALSE:
            issues.append(
                _issue(
                    "done_value",
                    f"done value {raw[columns.done]!r} not recognised; treated as not done",
                    line,
                    severity="warning",
                    row_no=no,
                )
            )
        raw_rows.append(raw)
        rows.append(
            PromptRow(
                no=no,
                folder=raw[columns.folder],
                file_name=raw[columns.file_name],
                prompt=raw[columns.prompt],
                done=done_value in DONE_TRUE,
                reference=raw.get(columns.reference, "").strip(),
                line=line,
            )
        )
    parsed = PromptCsv(
        fieldnames=fieldnames,
        rows=rows,
        raw_rows=raw_rows,
        sha256=hashlib.sha256(data).hexdigest(),
    )
    return parsed, issues


def select_rows(
    rows: list[PromptRow],
    *,
    from_no: int | None = None,
    to_no: int | None = None,
    include_done: bool = False,
) -> list[PromptRow]:
    """Rows to run, in ascending `no`: within `[from_no, to_no]`, skipping done rows."""
    chosen = [
        row
        for row in rows
        if (from_no is None or row.no >= from_no)
        and (to_no is None or row.no <= to_no)
        and (include_done or not row.done)
    ]
    return sorted(chosen, key=lambda row: row.no)
