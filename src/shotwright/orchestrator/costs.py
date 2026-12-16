"""Keeps the run's saved spending in step with the router's usage totals.

Images and inspections are saved on their attempts and style analyses on their folder,
each from its own call. Anything else the router paid for in this session (chiefly images
billed but returned unusable) is saved as the run's `other_cost_usd`, on top of what earlier
sessions spent, so the run total always matches the providers' charges.
"""

from __future__ import annotations

import threading

from agentkit.llm import RunUsage

from shotwright.schemas import RunState
from shotwright.tools.run_store import RunStore


def session_budget(state: RunState) -> float:
    """The cap left for a new session: the run's cap minus everything already spent."""
    return max(0.0, state.max_cost_usd - state.spent_usd)


class CostLedger:
    def __init__(self, store: RunStore, usage: RunUsage) -> None:
        self._store = store
        self._usage = usage
        self._base = store.state.other_cost_usd
        self._attributed = 0.0  # costs saved on attempts or folders in this session
        self._lock = threading.Lock()

    def attributed(self, cost_usd: float) -> None:
        """A cost was saved where it belongs (an attempt or a folder)."""
        with self._lock:
            self._attributed += cost_usd

    def sync(self) -> None:
        """Save this session's unattributed spending."""
        with self._lock:
            other = max(0.0, self._usage.cost_usd - self._attributed)
            self._store.set_other_cost(round(self._base + other, 9))
