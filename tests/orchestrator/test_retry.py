"""Which provider errors are waited out, and the backoff schedule."""

from __future__ import annotations

from agentkit.llm import LLMError

from shotwright.orchestrator.retry import BACKOFF_SECONDS, Backoff, is_transient


def wrapped(cause: BaseException) -> LLMError:
    error = LLMError("request failed")
    error.__cause__ = cause
    return error


class RateLimitError(Exception):
    pass


class Status(Exception):
    def __init__(self, code: int) -> None:
        super().__init__(code)
        self.status_code = code


def test_transient_causes() -> None:
    assert is_transient(wrapped(RateLimitError()))
    assert is_transient(wrapped(TimeoutError()))
    assert is_transient(wrapped(Status(503)))
    assert is_transient(wrapped(Status(529)))
    assert not is_transient(wrapped(Status(400)))
    assert not is_transient(LLMError("Image call returned no image data."))


def test_backoff_schedule() -> None:
    waits: list[float] = []
    backoff = Backoff(sleep=waits.append)
    assert [backoff.wait(n) for n in range(5)] == [True, True, True, True, False]
    assert waits == list(BACKOFF_SECONDS)
