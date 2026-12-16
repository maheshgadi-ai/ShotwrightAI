"""Stub models for evaluation tests: no SDK, behaviour chosen per call."""

from __future__ import annotations

import threading

from agentkit.llm import BudgetExceeded, RunUsage

from fakes import CARD, StubAnalyst, png, verdict
from shotwright.evals.models import EvalModels
from shotwright.llm import ImageResult
from shotwright.schemas import CallCost, Inspection, InspectorVerdict
from shotwright.schemas.evals import Judgement, JudgeVerdict


class StubProvider:
    """Records (text, number of reference images) per call."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, int]] = []
        self._lock = threading.Lock()

    def generate(self, text, references, *, size):
        with self._lock:
            self.calls.append((text, len(references)))
        return ImageResult(png("good"), "stub-image", 0.05, 5000, 1770)


class RecordingInspector:
    """Fails `no_extra_objects` on images whose path contains `extra_in`; stops at the cost
    cap after `cap_after` calls."""

    def __init__(self, extra_in: str = "\0", cap_after: int | None = None) -> None:
        self.inputs = []
        self.extra_in = extra_in
        self.cap_after = cap_after
        self._lock = threading.Lock()

    def run(self, data):
        with self._lock:
            if self.cap_after is not None and len(self.inputs) >= self.cap_after:
                raise BudgetExceeded("cap reached")
            self.inputs.append(data)
        failed = {}
        if self.extra_in in data.image_path:
            failed["no_extra_objects"] = "a milk pouch behind the cup"
        return Inspection(
            verdict=InspectorVerdict.model_validate(verdict(**failed)),
            cost=CallCost(cost_usd=0.01, model="stub-vision"),
        )


class PreferringJudge:
    """Always prefers the option whose images come from `arm` (else answers `first`)."""

    def __init__(self, arm: str = "image") -> None:
        self.arm = arm
        self.inputs = []
        self._lock = threading.Lock()

    def run(self, data):
        with self._lock:
            self.inputs.append(data)
        paths = data.image_paths
        first, second = (paths[0], paths[2]) if data.question == "consistency" else paths[1:3]
        marker = f"/{self.arm}/"
        choice = "first" if marker in first else "second" if marker in second else "first"
        return Judgement(
            verdict=JudgeVerdict(reasoning="softer light", choice=choice),
            cost=CallCost(cost_usd=0.002, model="stub-judge"),
        )


def stub_models(inspector=None, judge=None, provider=None) -> EvalModels:
    return EvalModels(
        inspector=inspector or RecordingInspector(),
        analyst=StubAnalyst(cost=0.03),
        judge=judge or PreferringJudge(),
        provider=provider or StubProvider(),
        usage=RunUsage(),
    )


__all__ = ["CARD", "PreferringJudge", "RecordingInspector", "StubProvider", "stub_models"]
