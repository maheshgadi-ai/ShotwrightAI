"""Output folders and files: resolve safely, never write outside the chosen folder.

Every write target is `<root>/<folder>/<file_name>` with both parts checked as single,
safe path components, and the final path (symlinks resolved) must stay inside `root`.
"""

from __future__ import annotations

import os
import tempfile
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Literal

from shotwright.tools.names import file_name_problems, folder_problems

OverwritePolicy = Literal["ask", "skip", "overwrite", "keep_both"]


class OutputPathError(ValueError):
    """An output folder or file path is unusable or unsafe."""


class OverwriteDecisionNeeded(OutputPathError):
    """A file exists and the policy is `ask`: the interface must ask the user first."""

    def __init__(self, path: Path) -> None:
        super().__init__(f"{path} already exists; choose skip, overwrite or keep both")
        self.path = path


@dataclass(frozen=True)
class WritePlan:
    """What to do for one file: write it at `path`, or skip it."""

    action: Literal["write", "skip"]
    path: Path
    existed: bool


def expand(path: str | Path) -> Path:
    """Expand `~` and make the path absolute, resolving symlinks."""
    return Path(path).expanduser().resolve()


def check_output_root(path: str | Path) -> Path:
    """Check, without creating anything, that `path` is (or can become) a writable folder.

    Raises:
        OutputPathError: If it is a file, or neither it nor its nearest existing parent
            is writable.
    """
    root = expand(path)
    if root.exists() and not root.is_dir():
        raise OutputPathError(f"Output path is not a folder: {root}")
    existing = root
    while not existing.exists():
        existing = existing.parent
    if not existing.is_dir() or not os.access(existing, os.W_OK | os.X_OK):
        raise OutputPathError(f"Output folder is not writable: {existing}")
    return root


def prepare_output_root(path: str | Path) -> Path:
    """Create the output folder if needed and prove it is writable with a probe file.

    Raises:
        OutputPathError: If it can't be created or written.
    """
    root = check_output_root(path)
    try:
        root.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=root, prefix=".shotwright-probe-"):
            pass
    except OSError as exc:
        raise OutputPathError(f"Output folder is not writable: {root} ({exc})") from exc
    return root


def new_run_dir(root: Path, job_slug: str, now: datetime | None = None) -> Path:
    """Create `<root>/<YYYYMMDD-HHMMSS>-<job>` (with `-2`, `-3`... if taken) and return it."""
    stamp = (now or datetime.now()).strftime("%Y%m%d-%H%M%S")
    base = f"{stamp}-{job_slug}"
    for n in range(1, 1000):
        candidate = root / (base if n == 1 else f"{base}-{n}")
        try:
            candidate.mkdir(parents=True)
        except FileExistsError:
            continue
        return candidate
    raise OutputPathError(f"Could not create a run folder for {base} in {root}")


def inside(path: Path, root: Path) -> bool:
    """True if `path`, with symlinks resolved, is `root` or inside it."""
    return path.resolve().is_relative_to(root.resolve())


def safe_target(root: Path, folder: str, file_name: str) -> Path:
    """Return `<root>/<folder>/<file_name>`, refusing unsafe names and escapes.

    Raises:
        OutputPathError: If a name is unsafe, or the path (following symlinks) leaves root.
    """
    problems = [f"folder {folder!r} {p}" for p in folder_problems(folder)]
    problems += [f"file_name {file_name!r} {p}" for p in file_name_problems(file_name)]
    if problems:
        raise OutputPathError("; ".join(problems))
    target = root / folder / file_name
    if not inside(target, root):
        raise OutputPathError(f"{folder}/{file_name} resolves outside the output folder {root}")
    return target


def keep_both_path(path: Path) -> Path:
    """The first free `name-2.ext`, `name-3.ext`, ... next to `path`."""
    n = 2
    while (candidate := path.with_name(f"{path.stem}-{n}{path.suffix}")).exists():
        n += 1
    return candidate


def plan_write(root: Path, folder: str, file_name: str, policy: OverwritePolicy) -> WritePlan:
    """Decide where (and whether) to write one file under the overwrite policy.

    Raises:
        OverwriteDecisionNeeded: If the file exists and the policy is `ask`.
        OutputPathError: If the target is unsafe.
    """
    target = safe_target(root, folder, file_name)
    if not target.exists():
        return WritePlan("write", target, existed=False)
    if policy == "ask":
        raise OverwriteDecisionNeeded(target)
    if policy == "skip":
        return WritePlan("skip", target, existed=True)
    if policy == "overwrite":
        return WritePlan("write", target, existed=True)
    return WritePlan("write", keep_both_path(target), existed=True)


def find_conflicts(root: Path, targets: Iterable[tuple[str, str]]) -> list[Path]:
    """Existing files among `(folder, file_name)` targets, so the interface can ask once."""
    found = []
    for folder, file_name in targets:
        target = safe_target(root, folder, file_name)
        if target.exists():
            found.append(target)
    return found


def atomic_write(path: Path, data: bytes, *, root: Path) -> Path:
    """Write `data` to `path` (inside `root`) via a temp file and rename; never half-written.

    Raises:
        OutputPathError: If `path` (or a symlinked parent) leads outside `root`.
    """
    if not inside(path, root):
        raise OutputPathError(f"Refusing to write outside {root}: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    if not inside(path, root):  # a parent created above could be a symlink out
        raise OutputPathError(f"Refusing to write outside {root}: {path}")
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise
    return path
