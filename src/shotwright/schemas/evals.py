"""Evaluation records: the judge's input and verdict, and one line per billed eval call.

Billed evaluations append one record per call to a JSON-lines journal as they go, so an
interrupted evaluation continues where it stopped without paying twice.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from shotwright.schemas.agents import CallCost
from shotwright.schemas.run_state import TextSuspect

# How the reference reaches the image model in the reference comparison. `image` and `card`
# are the two run modes; `none` (no reference at all) exists only for this comparison.
Arm = Literal["image", "card", "none"]
ARMS: tuple[Arm, ...] = ("image", "card", "none")
Question = Literal["consistency", "fidelity"]
Choice = Literal["first", "second", "tie"]


class JudgeInput(BaseModel):
    """`consistency`: images 1-2 are one pair, 3-4 another (two rows, each pair from one
    arm). `fidelity`: image 1 is the reference, images 2 and 3 are one row from two arms."""

    question: Question
    image_paths: list[str] = Field(min_length=3, max_length=4)


class JudgeVerdict(BaseModel):
    """Which option the judge preferred, and why."""

    reasoning: str = Field(description="Two or three sentences comparing the options")
    choice: Choice = Field(description="first, second, or tie if neither is clearly better")


class Judgement(BaseModel):
    verdict: JudgeVerdict
    cost: CallCost


class CodeOutcome(BaseModel):
    """The code checks on one labelled image: which failed, and its weak text hits."""

    file: str
    failed: list[str] = Field(default_factory=list)
    suspects: list[TextSuspect] = Field(default_factory=list)
    fill: float | None = None


class InspectorRecord(BaseModel):
    """One planted-defect image inspected at one size."""

    file: str
    size: int
    passed: bool | None = None  # None: the call failed (see `error`)
    failed: list[str] = Field(default_factory=list)  # findings (and counts/suspects) failed
    cost_usd: float = 0.0
    error: str | None = None


class ArmRecord(BaseModel):
    """One image made for the reference comparison: one row, one arm, one repeat."""

    arm: Arm
    repeat: int = Field(ge=1)
    no: int
    folder: str
    file: str | None = None  # relative to the evaluation folder
    code_failed: list[str] = Field(default_factory=list)
    fill: float | None = None
    background_rgb: tuple[int, int, int] | None = None
    inspector_failed: list[str] = Field(default_factory=list)
    inspected: bool = False
    extra_objects: str = ""  # the inspector's no_extra_objects detail when it failed
    image_cost_usd: float = 0.0
    inspection_cost_usd: float = 0.0
    error: str | None = None

    @property
    def passed(self) -> bool:
        return self.file is not None and not self.code_failed and not self.inspector_failed


class JudgeRecord(BaseModel):
    """One judge call: a comparison of arm `a` with arm `b`, in one presentation order."""

    question: Question
    repeat: int
    a: Arm
    b: Arm
    rows: tuple[int, ...]  # fidelity: one row; consistency: two rows
    a_first: bool
    choice: Choice | None = None  # as the judge answered, by position
    reasoning: str = ""
    cost_usd: float = 0.0
    error: str | None = None

    @property
    def winner(self) -> Arm | Literal["tie"] | None:
        """The arm the judge preferred, mapped back from its position."""
        if self.choice is None:
            return None
        if self.choice == "tie":
            return "tie"
        first, second = (self.a, self.b) if self.a_first else (self.b, self.a)
        return first if self.choice == "first" else second
