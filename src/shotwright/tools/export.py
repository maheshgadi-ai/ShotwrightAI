"""Export a run: approved images as `<target>/<folder>/<file_name>`, the manifest, the CSV
with `done` filled in, and a zip. Only rows a person approved are exported.

With `output.whiten_background`, the exported copy's near-white background is mapped to pure
white; the run's stored attempts are never changed.

The source CSV is changed only when asked, and only if it is byte for byte the CSV the
run started from.
"""

from __future__ import annotations

import csv
import hashlib
import io
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

from shotwright.schemas import JobConfig, RowState, RunState
from shotwright.tools.encode import encode, output_format
from shotwright.tools.paths import OverwritePolicy, atomic_write, plan_write
from shotwright.tools.run_store import CSV_FILE
from shotwright.tools.whiten import whiten_image

MANIFEST_FILE = "manifest.csv"
DONE_CSV_FILE = "prompts-done.csv"
MANIFEST_COLUMNS = (
    "no",
    "folder",
    "file_name",
    "status",
    "attempts",
    "checks",
    "skip_reason",
    "override_reason",
    "reference_mode",
    "image_cost_usd",
    "inspection_cost_usd",
    "analysis_cost_usd",
    "cost_usd",
    "image_sha256",
    "exported_to",
)


class ExportError(RuntimeError):
    """The export can't be done as asked (for example, the source CSV has changed)."""


@dataclass
class ExportResult:
    target: Path
    written: list[Path] = field(default_factory=list)
    skipped: list[Path] = field(default_factory=list)
    manifest: Path | None = None
    done_csv: Path | None = None
    zip_file: Path | None = None
    source_updated: bool = False


def export_targets(state: RunState) -> list[tuple[str, str]]:
    """`(folder, file_name)` of every approved row, to check for existing files first."""
    return [(r.folder, r.file_name) for r in state.rows if r.status == "approved"]


def export_run(
    run_dir: Path,
    state: RunState,
    job: JobConfig,
    *,
    target: Path | None = None,
    policy: OverwritePolicy = "ask",
    make_zip: bool = True,
    update_source: bool = False,
) -> ExportResult:
    """Raises `OverwriteDecisionNeeded` if a file exists and `policy` is `ask`, and
    `ExportError` if the source CSV can't be updated safely."""
    root = target or run_dir
    result = ExportResult(root)
    exported: dict[int, tuple[Path, str]] = {}
    for row in state.rows:
        attempt = row.chosen
        if row.status != "approved" or attempt is None or attempt.image_file is None:
            continue
        plan = plan_write(root, row.folder, row.file_name, policy)
        if plan.action == "skip":
            result.skipped.append(plan.path)
            continue
        fmt = output_format(row.file_name, job.output)
        data = (run_dir / attempt.image_file).read_bytes()
        if job.output.whiten_background:
            data = whiten_image(data, job.checks)  # the exported copy only
        data = encode(data, fmt, job.output.quality)
        atomic_write(plan.path, data, root=root)
        exported[row.no] = (plan.path, hashlib.sha256(data).hexdigest())
        result.written.append(plan.path)

    manifest = manifest_csv(state, root, exported)
    result.manifest = atomic_write(root / MANIFEST_FILE, manifest, root=root)
    original = (run_dir / CSV_FILE).read_bytes()
    done = done_csv(original, job, set(exported))
    result.done_csv = atomic_write(root / DONE_CSV_FILE, done, root=root)
    if update_source:
        result.source_updated = _update_source(state, done)
    if make_zip:
        result.zip_file = _zip(root, state, result)
    return result


def _reference_mode(row: RowState) -> str:
    """The chosen attempt's reference mode, else the last attempt's (a skipped row's)."""
    attempt = row.chosen or (row.attempts[-1] if row.attempts else None)
    return (attempt.reference_mode or "") if attempt else ""


def _check_summary(row: RowState) -> str:
    attempt = row.chosen or (row.attempts[-1] if row.attempts else None)
    if attempt is None or attempt.passed is None:
        return ""
    failed = [c.name for c in attempt.checks if not c.passed]
    if attempt.error:
        failed.append("error")
    if attempt.override is not None:
        return f"overridden by a person: {', '.join(attempt.override.findings)}"
    return f"failed: {', '.join(failed)}" if failed else f"all {len(attempt.checks)} passed"


def manifest_csv(state: RunState, root: Path, exported: dict[int, tuple[Path, str]]) -> bytes:
    out = io.StringIO()
    writer = csv.DictWriter(out, fieldnames=MANIFEST_COLUMNS, lineterminator="\n")
    writer.writeheader()
    for row in state.rows:
        path, digest = exported.get(row.no, (None, ""))
        chosen = row.chosen
        analysis = state.analysis_share(row)
        writer.writerow(
            {
                "no": row.no,
                "folder": row.folder,
                "file_name": row.file_name,
                "status": row.status,
                "attempts": len(row.attempts),
                "checks": _check_summary(row),
                "skip_reason": row.skip_reason or "",
                "override_reason": chosen.override.reason if chosen and chosen.override else "",
                "reference_mode": _reference_mode(row),
                "image_cost_usd": f"{row.image_cost_usd:.6f}",
                "inspection_cost_usd": f"{row.inspection_cost_usd:.6f}",
                "analysis_cost_usd": f"{analysis:.6f}",
                "cost_usd": f"{row.cost_usd + analysis:.6f}",
                "image_sha256": digest or (chosen.image_sha256 if chosen else "") or "",
                "exported_to": path.relative_to(root).as_posix() if path else "",
            }
        )
    return out.getvalue().encode("utf-8")


def done_csv(original: bytes, job: JobConfig, exported: set[int]) -> bytes:
    """The CSV with `done` set to `yes` for exported rows; everything else unchanged
    (columns, order, other values, BOM and line endings). A missing `done` column is added."""
    bom = original.startswith(b"\xef\xbb\xbf")
    newline = "\r\n" if b"\r\n" in original else "\n"
    reader = csv.reader(io.StringIO(original.decode("utf-8-sig"), newline=""))
    records = list(reader)
    header = records[0]
    cols = job.columns
    if cols.done not in header:
        header = [*header, cols.done]
        records = [header] + [[*r, ""] if any(c.strip() for c in r) else r for r in records[1:]]
    no_at, done_at = header.index(cols.no), header.index(cols.done)
    for record in records[1:]:
        no = record[no_at].strip() if len(record) == len(header) else ""
        if no.lstrip("-").isdigit() and int(no) in exported:
            record[done_at] = "yes"
    out = io.StringIO()
    csv.writer(out, lineterminator=newline).writerows(records)
    return (b"\xef\xbb\xbf" if bom else b"") + out.getvalue().encode("utf-8")


def _update_source(state: RunState, done: bytes) -> bool:
    if not state.source_csv:
        raise ExportError("This run doesn't record its source CSV")
    source = Path(state.source_csv)
    if not source.is_file():
        raise ExportError(f"The source CSV is gone: {source}")
    if hashlib.sha256(source.read_bytes()).hexdigest() != state.csv_sha256:
        raise ExportError(
            f"{source} has changed since the run started; not updating it. "
            f"Use {DONE_CSV_FILE} from the export instead."
        )
    atomic_write(source, done, root=source.parent)
    return True


def _zip(root: Path, state: RunState, result: ExportResult) -> Path:
    path = root / f"{state.run_id}.zip"
    files = [*result.written, *(p for p in (result.manifest, result.done_csv) if p)]
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        for file in sorted(files):
            info = zipfile.ZipInfo(
                file.relative_to(root).as_posix(), date_time=(2026, 1, 1, 0, 0, 0)
            )
            info.compress_type = zipfile.ZIP_DEFLATED
            archive.writestr(info, file.read_bytes())
    return atomic_write(path, buffer.getvalue(), root=root)
