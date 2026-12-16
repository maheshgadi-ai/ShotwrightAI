"""Run billed evaluation calls a few at a time, stopping cleanly at the cost cap."""

from __future__ import annotations

import threading
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import TypeVar

from agentkit.llm import BudgetExceeded

T = TypeVar("T")


@dataclass
class CallRun:
    done: int = 0
    stopped: str | None = None  # why the run stopped early (the cost cap)
    errors: list[str] = field(default_factory=list)


def run_calls(
    items: Iterable[T],
    call: Callable[[T], None],
    *,
    concurrency: int,
    on_done: Callable[[T], None] = lambda _item: None,
) -> CallRun:
    """Call `call(item)` for each item, `concurrency` at a time. The cost cap
    (`BudgetExceeded`) stops new calls; other errors are for `call` to record."""
    result = CallRun()
    stop = threading.Event()
    lock = threading.Lock()

    def one(item: T) -> None:
        if stop.is_set():
            return
        try:
            call(item)
        except BudgetExceeded as exc:
            stop.set()
            with lock:
                result.stopped = f"the cost cap was reached: {exc}"
            return
        with lock:
            result.done += 1
        on_done(item)

    with ThreadPoolExecutor(max_workers=max(1, concurrency)) as pool:
        for future in [pool.submit(one, item) for item in items]:
            future.result()
    return result
