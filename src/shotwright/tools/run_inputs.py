"""A new run's own copies of its CSV, reference images and job settings."""

from __future__ import annotations

import shutil
from pathlib import Path

from shotwright.schemas import JobConfig, PromptRow
from shotwright.tools.jobs import dump_job

REFERENCES_DIR = "references"
ROW_REFERENCES_DIR = "rows"


def snapshot_inputs(
    run_dir: Path, job: JobConfig, rows: list[PromptRow], *, csv_name: str, job_name: str
) -> None:
    """Copy the CSV, each folder's reference and the `rows`' own references into `run_dir`,
    and write the job with its paths pointing at the copies."""
    shutil.copyfile(job.csv, run_dir / csv_name)
    refs = run_dir / REFERENCES_DIR
    refs.mkdir()
    copied = {}
    for folder, source in job.references.items():
        copied[folder] = refs / f"{folder}{source.suffix.lower()}"
        shutil.copyfile(source, copied[folder])
    row_refs = refs / ROW_REFERENCES_DIR
    for row in rows:
        if row.reference:
            (row_refs / row.reference).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(job.reference_for(row), row_refs / row.reference)
    snapshot = job.model_copy(
        update={
            "csv": run_dir / csv_name,
            "references": copied,
            "reference_dir": row_refs if row_refs.is_dir() else None,
        }
    )
    dump_job(snapshot, run_dir / job_name, base=run_dir)
