"""Transient provider errors (rate limits, timeouts, overloaded or failing servers).

The SDKs already retry these a few times with backoff. When they still fail, the batch
waits longer and tries the row again, without counting an attempt: nothing was billed, or
the image never arrived. Errors are classified by the SDK exception the library keeps as the
cause, by status code or class name, so no SDK is imported here.
"""

from __future__ import annotations

import time
from collections.abc import Callable

TRANSIENT_STATUS = frozenset({408, 409, 429, 500, 502, 503, 504, 529})
TRANSIENT_NAMES = frozenset(
    {
        "RateLimitError",
        "APIConnectionError",
        "APITimeoutError",
        "InternalServerError",
        "OverloadedError",
        "ServiceUnavailableError",
    }
)
BACKOFF_SECONDS = (10.0, 30.0, 60.0, 120.0)


def is_transient(exc: BaseException) -> bool:
    """True if `exc`, or any exception in its cause chain, is worth waiting out."""
    seen: set[int] = set()
    current: BaseException | None = exc
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        if isinstance(current, TimeoutError | ConnectionError):
            return True
        if type(current).__name__ in TRANSIENT_NAMES:
            return True
        if getattr(current, "status_code", None) in TRANSIENT_STATUS:
            return True
        current = current.__cause__ or current.__context__
    return False


class Backoff:
    """Waits between tries of one row: 10 s, 30 s, 60 s, 120 s, then gives up."""

    def __init__(
        self,
        delays: tuple[float, ...] = BACKOFF_SECONDS,
        sleep: Callable[[float], object] = time.sleep,
    ) -> None:
        self.delays = delays
        self._sleep = sleep

    def wait(self, tries: int) -> bool:
        """Wait before try `tries + 1`; False when no tries are left."""
        if tries >= len(self.delays):
            return False
        self._sleep(self.delays[tries])
        return True
