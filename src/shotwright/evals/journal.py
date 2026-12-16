"""A JSON-lines journal of billed evaluation calls: appended as each call returns, so an
interrupted evaluation resumes without repeating (or paying for) finished calls."""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Generic, TypeVar

from pydantic import BaseModel

T = TypeVar("T", bound=BaseModel)


class Journal(Generic[T]):
    def __init__(self, path: Path, model: type[T]) -> None:
        self.path = path
        self.model = model
        self._lock = threading.Lock()

    def load(self) -> list[T]:
        """Every record so far. A torn last line (a crash mid-write) is ignored."""
        if not self.path.is_file():
            return []
        records = []
        for line in self.path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                records.append(self.model.model_validate_json(line))
            except ValueError:
                continue
        return records

    def append(self, record: T) -> None:
        with self._lock:
            torn = self._ends_mid_line()
            with self.path.open("a", encoding="utf-8") as handle:
                handle.write(("\n" if torn else "") + record.model_dump_json() + "\n")
                handle.flush()

    def _ends_mid_line(self) -> bool:
        """True if the file ends without a newline (a crash mid-write): the next record
        then starts on a line of its own."""
        if not self.path.is_file() or self.path.stat().st_size == 0:
            return False
        with self.path.open("rb") as handle:
            handle.seek(-1, 2)
            return handle.read(1) != b"\n"
