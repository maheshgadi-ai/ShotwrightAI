"""Load `job.yaml`, resolving its relative paths against the file's own folder."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml
from pydantic import ValidationError

from shotwright.schemas import JobConfig


class JobConfigError(ValueError):
    """`job.yaml` is missing, malformed, or invalid. The message lists every problem."""


def _resolve(path: Path, base: Path) -> Path:
    path = path.expanduser()
    return path if path.is_absolute() else (base / path).resolve()


def load_job(path: Path) -> JobConfig:
    """Read and validate `job.yaml`; `csv`, `references` and `reference_dir` become absolute paths.

    Raises:
        JobConfigError: Naming every invalid field at once.
    """
    path = Path(path).expanduser().resolve()
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise JobConfigError(f"Job file not found: {path}") from exc
    except (yaml.YAMLError, UnicodeDecodeError) as exc:
        raise JobConfigError(f"{path.name} is not valid YAML: {exc}") from exc
    if not isinstance(data, dict):
        raise JobConfigError(f"{path.name} must contain a mapping at the top level")
    try:
        job = JobConfig.model_validate(data)
    except ValidationError as exc:
        lines = [
            f"  {'.'.join(str(p) for p in err['loc']) or '(top level)'}: {err['msg']}"
            for err in exc.errors()
        ]
        raise JobConfigError(f"{path.name} is invalid:\n" + "\n".join(lines)) from exc
    base = path.parent
    return job.model_copy(
        update={
            "csv": _resolve(job.csv, base),
            "references": {k: _resolve(v, base) for k, v in job.references.items()},
            "reference_dir": _resolve(job.reference_dir, base) if job.reference_dir else None,
        }
    )


def dump_job(job: JobConfig, path: Path, *, base: Path) -> None:
    """Write `job` as YAML, with paths inside `base` written relative to it."""

    def rel(p: Path) -> str:
        return p.relative_to(base).as_posix() if p.is_relative_to(base) else str(p)

    data: dict[str, Any] = job.model_dump(mode="json")
    data["csv"] = rel(job.csv)
    data["references"] = {k: rel(v) for k, v in job.references.items()}
    if job.reference_dir:
        data["reference_dir"] = rel(job.reference_dir)
    path.write_text(yaml.safe_dump(data, sort_keys=False, allow_unicode=True), encoding="utf-8")
