"""The inspector's verdict as check results: its findings, its rulings on weak OCR hits,
and the counts it reports, judged in code against the job's count tolerance.

The inspector counts; code decides what a wrong count means. A count is *sold* when the
number is what the customer buys: "a pack of 6", "a dozen eggs", "a pair of", or a number of
containers ("two bottles", "three glass jars"). A sold count must be exact. Any other count
(six carrots, five tomatoes on the vine, a few nuts) describes a loose group, and being off by
up to `count_tolerance` is recorded as a note, not a failure.

The decision rests on the prompt's own words, quoted by the inspector. A quoted phrase that
isn't in the prompt is treated as sold, so a misquote can only make the rule stricter.
"""

from __future__ import annotations

import re

from shotwright.schemas import CheckResult, InspectorVerdict, ItemCount, TextSuspect
from shotwright.schemas.agents import INSPECTOR_FINDINGS

_CONTAINERS = (
    "bottle|jar|can|tin|carton|pack|packet|box|bag|pouch|tub|sachet|tray|crate|case|"
    "bundle|set|multipack|punnet|bar|loaf|cup|tube"
)
_SOLD = re.compile(
    rf"\b(?:dozen|pair|(?:\d+|[a-z]+)[- ]pack|(?:{_CONTAINERS})(?:e?s)?)\b", re.IGNORECASE
)


def _normal(text: str) -> str:
    return " ".join(text.lower().split())


def is_sold_count(phrase: str, prompt: str) -> bool:
    """True if the count in `phrase` is what is sold (exact), False for a loose group."""
    if _normal(phrase) not in _normal(prompt):
        return True  # not the prompt's words: be strict
    return _SOLD.search(phrase) is not None


def judge_counts(counts: list[ItemCount], prompt: str, tolerance: int) -> CheckResult:
    """One `count` result for every count the inspector reported."""
    if not counts:
        return CheckResult(
            name="count",
            passed=True,
            applicable=False,
            source="inspector",
            detail="no counts reported",
        )
    parts, failed = [], False
    for c in counts:
        sold = is_sold_count(c.phrase, prompt)
        off = abs(c.found - c.asked)
        kind = "sold, exact" if sold else f"loose, within {tolerance}"
        if off == 0:
            verdict = "ok"
        elif not sold and off <= tolerance:
            verdict = "note"
        else:
            verdict, failed = "FAIL", True
        parts.append(f"{c.item}: found {c.found}, asked {c.asked} ({kind}): {verdict}")
    return CheckResult(name="count", passed=not failed, source="inspector", detail="; ".join(parts))


def inspector_results(verdict: InspectorVerdict) -> list[CheckResult]:
    """The inspector's findings as check results (each failed finding is a failed check)."""
    failed = dict(verdict.failures())
    results = [
        CheckResult(
            name=name,
            passed=name not in failed,
            detail=failed.get(name, getattr(verdict, name).detail),
            source="inspector",
        )
        for name in INSPECTOR_FINDINGS
    ]
    if "verdict" in failed:
        results.append(
            CheckResult(name="verdict", passed=False, detail=failed["verdict"], source="inspector")
        )
    return results


def rule_on_suspects(suspects: list[TextSuspect], verdict: InspectorVerdict) -> CheckResult:
    """The inspector's ruling on each weak OCR hit, as one check result. A suspect it didn't
    rule on counts as text: weak evidence is cleared only by an explicit "not text"."""
    rulings = {r.id: r for r in verdict.suspect_rulings}
    ruled = []
    for suspect in suspects:
        ruling = rulings.get(suspect.id)
        ruled.append(
            suspect.model_copy(
                update={
                    "ruling": "text" if ruling is None or ruling.is_text else "not_text",
                    "ruling_detail": ruling.detail if ruling else "no ruling given",
                }
            )
        )
    confirmed = [s for s in ruled if s.ruling == "text"]
    if confirmed:
        shown = "; ".join(f"{s.text!r}: {s.ruling_detail}" for s in confirmed[:3])
        detail = f"{len(confirmed)} of {len(ruled)} suspect(s) are text: {shown}"
    else:
        detail = f"all {len(ruled)} suspect(s) ruled not text"
    return CheckResult(
        name="text_suspects",
        passed=not confirmed,
        detail=detail,
        source="inspector",
        suspects=ruled,
    )
