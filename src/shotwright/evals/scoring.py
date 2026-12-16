"""Precision and recall for the code checks and the inspector, scored separately.

Per check (code): a positive is an image whose label lists the check as "must fail". An
image whose label lists it only as "may also fail" is left out of that check's score.

Per defect type (either layer): each defect's images against the untouched images of the
same set. A defect image is caught when the layer rejects it; an untouched image the layer
rejects is a false alarm, shared by every defect's precision. A defect a layer isn't
expected to catch (a logo for the code checks, a grey background for the inspector) is
still reported, marked as not expected.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass

from shotwright.evals.defect_set import LabeledImage
from shotwright.schemas import CHECK_NAMES
from shotwright.schemas.evals import CodeOutcome


@dataclass(frozen=True)
class Score:
    tp: int = 0
    fp: int = 0
    fn: int = 0

    @property
    def precision(self) -> float | None:
        return self.tp / (self.tp + self.fp) if self.tp + self.fp else None

    @property
    def recall(self) -> float | None:
        return self.tp / (self.tp + self.fn) if self.tp + self.fn else None


@dataclass(frozen=True)
class DefectRow:
    defect: str
    images: int
    caught: int
    false_alarms: int  # untouched images rejected (the same for every defect)
    good_images: int
    expected: bool  # this layer is expected to catch the defect
    detail: str = ""  # code: caught by the labelled check; text: fails vs suspects

    @property
    def score(self) -> Score:
        return Score(self.caught, self.false_alarms, self.images - self.caught)


def check_scores(
    labels: Iterable[LabeledImage], outcomes: dict[str, CodeOutcome]
) -> dict[str, Score]:
    """Precision and recall of each code check over the set."""
    counts = {name: [0, 0, 0] for name in CHECK_NAMES}
    for label in labels:
        failed = set(outcomes[label.file].failed)
        for name, c in counts.items():
            must = name in label.expected_code_failures
            if not must and name in label.allowed_code_failures:
                continue
            hit = name in failed
            c[0] += must and hit
            c[1] += hit and not must
            c[2] += must and not hit
    return {name: Score(*c) for name, c in counts.items()}


def defect_rows(
    labels: list[LabeledImage],
    rejected: Callable[[LabeledImage], bool | None],
    expected: Callable[[LabeledImage], bool],
    detail: Callable[[list[LabeledImage]], str] = lambda _images: "",
) -> list[DefectRow]:
    """One row per defect type, in the set's order. `rejected` returning None (no result
    for that image, such as a failed call) leaves the image out."""
    known = [label for label in labels if rejected(label) is not None]
    good = [label for label in known if label.defect == "good"]
    false_alarms = sum(bool(rejected(label)) for label in good)
    rows = []
    for defect in dict.fromkeys(label.defect for label in known if label.defect != "good"):
        images = [label for label in known if label.defect == defect]
        rows.append(
            DefectRow(
                defect=defect,
                images=len(images),
                caught=sum(bool(rejected(label)) for label in images),
                false_alarms=false_alarms,
                good_images=len(good),
                expected=expected(images[0]),
                detail=detail(images),
            )
        )
    return rows


def code_defect_rows(
    labels: list[LabeledImage], outcomes: dict[str, CodeOutcome]
) -> list[DefectRow]:
    """Per defect: rejected by any code check; the detail says how many by a labelled check
    and, for text defects, how many failed outright and how many were only suspects."""

    def detail(images: list[LabeledImage]) -> str:
        labelled = sum(
            bool(set(outcomes[i.file].failed) & i.expected_code_failures) for i in images
        )
        parts = [f"labelled check {labelled}/{len(images)}"]
        if any("text" in i.expected_code_failures for i in images):
            fails = sum("text" in outcomes[i.file].failed for i in images)
            suspects = sum(
                "text" not in outcomes[i.file].failed and bool(outcomes[i.file].suspects)
                for i in images
            )
            parts.append(f"text fail {fails}, suspect only {suspects}")
        return "; ".join(parts)

    return defect_rows(
        labels,
        rejected=lambda label: bool(outcomes[label.file].failed),
        expected=lambda label: bool(label.expected_code_failures),
        detail=detail,
    )


def text_catches(labels: list[LabeledImage], outcomes: dict[str, CodeOutcome]) -> Score:
    """The text check on text defects, counting a suspect (sent to the inspector) as caught;
    false alarms are untouched images with a text failure or a suspect."""
    tp = fp = fn = 0
    for label in labels:
        o = outcomes[label.file]
        flagged = "text" in o.failed or bool(o.suspects)
        if "text" in label.expected_code_failures:
            tp += flagged
            fn += not flagged
        elif label.defect == "good":
            fp += flagged
    return Score(tp, fp, fn)
