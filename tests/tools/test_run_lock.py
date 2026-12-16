"""One process per run: a second holder is refused; a crashed holder never blocks anyone."""

from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

import pytest

from shotwright.tools.run_lock import LOCK_FILE, RunLock, RunLocked

HOLD = """
import sys, time
from pathlib import Path
from shotwright.tools.run_lock import RunLock
lock = RunLock(Path(sys.argv[1])).acquire()
print("held", flush=True)
time.sleep(60)
"""


def test_a_second_holder_is_refused_and_told_who_holds_it(tmp_path: Path) -> None:
    with RunLock(tmp_path), pytest.raises(RunLocked, match=r"in use by pid \d+ on "):
        RunLock(tmp_path).acquire()
    with RunLock(tmp_path):  # released on exit
        pass


def test_another_process_holds_it_until_it_dies(tmp_path: Path) -> None:
    holder = subprocess.Popen(
        [sys.executable, "-c", HOLD, str(tmp_path)], stdout=subprocess.PIPE, text=True
    )
    try:
        assert holder.stdout is not None and holder.stdout.readline().strip() == "held"
        with pytest.raises(RunLocked, match=f"pid {holder.pid}"):
            RunLock(tmp_path).acquire()
    finally:
        holder.kill()  # a crash: no cleanup runs
        holder.wait()
    deadline = time.monotonic() + 5
    while True:
        try:
            RunLock(tmp_path).acquire().release()
            break
        except RunLocked:
            if time.monotonic() > deadline:
                raise
            time.sleep(0.05)
    assert (tmp_path / LOCK_FILE).exists()  # the file stays; the OS lock is what counts
