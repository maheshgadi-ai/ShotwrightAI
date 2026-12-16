"""Costs and rates measured from earlier runs, for the pre-run estimate."""

from __future__ import annotations

from pydantic import BaseModel


class MeasuredCosts(BaseModel):
    """Real costs and rates from earlier runs with the same models and image size."""

    runs: int = 0
    images: int = 0
    image_cost_usd: float = 0.0  # mean per image
    inspections: int = 0
    inspection_cost_usd: float = 0.0  # mean per inspection
    judged: int = 0  # attempts with a verdict
    failed: int = 0  # judged attempts that failed
    inspected: int = 0  # judged attempts that reached the inspector
    inspected_failed: int = 0  # ... and failed there
    # Failed attempts that were never reframed but could have been: with reframing on, each
    # would have gone to the inspector instead of failing.
    reframable: int = 0
    reframed: int = 0  # attempts whose image was reframed

    @property
    def failure_rate(self) -> float:
        """Share of judged attempts that failed, as recorded."""
        return self.failed / self.judged if self.judged else 0.0

    @property
    def inspected_share(self) -> float:
        """Share of judged attempts that reached the inspector, as recorded."""
        return self.inspected / self.judged if self.judged else 0.0

    def rates(self, *, reframe: bool, inspector_failure_rate: float) -> tuple[float, float]:
        """(failure rate, inspected share) per attempt. With reframing on, a reframable
        failure counts as an inspection that fails at `inspector_failure_rate`."""
        if not self.judged:
            return 0.0, 0.0
        if not reframe:
            return self.failure_rate, self.inspected_share
        failed = self.failed - self.reframable + self.reframable * inspector_failure_rate
        return failed / self.judged, (self.inspected + self.reframable) / self.judged
