"""Scoring, the journal, pairwise judging rules and the evaluation estimates. No models."""

from __future__ import annotations

from pathlib import Path

import pytest

from shotwright.config import Settings
from shotwright.evals.defect_set import LabeledImage
from shotwright.evals.estimates import (
    EvalEstimate,
    EvalLine,
    Prices,
    judge_calls,
    prices,
    reference_estimate,
)
from shotwright.evals.journal import Journal
from shotwright.evals.judging import plan_judging, summarize
from shotwright.evals.scoring import check_scores, code_defect_rows, defect_rows, text_catches
from shotwright.llm.cost import CostEstimate
from shotwright.schemas import TextSuspect
from shotwright.schemas.evals import ArmRecord, CodeOutcome, JudgeRecord


def label(file: str, defect: str, expected=(), allowed=(), inspector=False) -> LabeledImage:
    return LabeledImage(
        file=file,
        source=file.split("__")[0],
        defect=defect,
        prompt="p",
        expected_code_failures=frozenset(expected),
        allowed_code_failures=frozenset(allowed),
        inspector_should_fail=inspector,
    )


SUSPECT = TextSuspect(id=1, text="Ab", confidence=0.6, box=(1, 2, 30, 20))
LABELS = [
    label("a__good", "good"),
    label("b__good", "good"),
    label("a__crop", "crop", {"margin"}, {"fill"}, inspector=True),
    label("b__crop", "crop", {"margin"}, {"fill"}, inspector=True),
    label("a__text_curved", "text_curved", {"text"}, inspector=True),
    label("b__text_curved", "text_curved", {"text"}, inspector=True),
    label("a__logo", "logo", (), {"text"}, inspector=True),
]
OUTCOMES = {
    "a__good": CodeOutcome(file="a__good"),
    "b__good": CodeOutcome(file="b__good", failed=["exposure"]),  # a false alarm
    "a__crop": CodeOutcome(file="a__crop", failed=["margin", "fill"]),
    "b__crop": CodeOutcome(file="b__crop", failed=["fill"]),  # rejected, wrong check
    "a__text_curved": CodeOutcome(file="a__text_curved", failed=["text"]),
    "b__text_curved": CodeOutcome(file="b__text_curved", suspects=[SUSPECT]),
    "a__logo": CodeOutcome(file="a__logo", failed=["text"]),  # allowed: not scored
}


def test_per_check_scores_leave_allowed_side_effects_out() -> None:
    scores = check_scores(LABELS, OUTCOMES)
    assert (scores["margin"].tp, scores["margin"].fp, scores["margin"].fn) == (1, 0, 1)
    assert scores["fill"].fp == 0  # fill failed only where it is allowed
    assert (scores["text"].tp, scores["text"].fp, scores["text"].fn) == (1, 0, 1)
    assert (scores["exposure"].fp, scores["exposure"].precision) == (1, 0.0)
    assert scores["exposure"].recall is None


def test_per_defect_rows_score_against_untouched_images() -> None:
    rows = {r.defect: r for r in code_defect_rows(LABELS, OUTCOMES)}
    crop = rows["crop"]
    assert (crop.images, crop.caught, crop.false_alarms, crop.good_images) == (2, 2, 1, 2)
    assert crop.score.recall == 1.0 and crop.score.precision == pytest.approx(2 / 3)
    assert crop.detail == "labelled check 1/2"
    curved = rows["text_curved"]
    assert curved.caught == 1
    assert curved.detail == "labelled check 1/2; text fail 1, suspect only 1"
    assert not rows["logo"].expected


def test_a_suspect_counts_as_a_text_catch() -> None:
    score = text_catches(LABELS, OUTCOMES)
    assert (score.tp, score.fn, score.fp) == (2, 0, 0)


def test_images_without_a_result_are_left_out() -> None:
    rows = defect_rows(
        LABELS,
        rejected=lambda lab: None if lab.file == "b__crop" else lab.defect != "good",
        expected=lambda lab: lab.inspector_should_fail,
    )
    crop = next(r for r in rows if r.defect == "crop")
    assert (crop.images, crop.caught, crop.false_alarms) == (1, 1, 0)


def test_the_journal_skips_a_torn_line(tmp_path: Path) -> None:
    journal = Journal(tmp_path / "j.jsonl", CodeOutcome)
    journal.append(CodeOutcome(file="a"))
    with journal.path.open("a") as handle:
        handle.write('{"file": "b", "fai')  # a crash mid-write
    journal.append(CodeOutcome(file="c"))
    assert [r.file for r in journal.load()] == ["a", "c"]


# ---- judging --------------------------------------------------------------------------


def arm(a: str, no: int, folder: str = "products") -> ArmRecord:
    return ArmRecord(arm=a, repeat=1, no=no, folder=folder, file=f"images/{a}/{no}.png")


def test_judging_plans_both_orders_for_fidelity_and_consecutive_pairs() -> None:
    records = {(r.arm, 1, r.no): r for a in ("image", "none") for r in (arm(a, 1), arm(a, 2))}
    records[("image", 1, 3)] = arm("image", 3, "categories")  # no `none` image: left out
    plan = plan_judging(records, ["image", "none"], 1)
    keys = sorted((c.question, c.rows, c.a_first) for c in plan)
    assert keys == [
        ("consistency", (1, 2), False),
        ("consistency", (1, 2), True),
        ("fidelity", (1,), False),
        ("fidelity", (1,), True),
        ("fidelity", (2,), False),
        ("fidelity", (2,), True),
    ]
    assert judge_calls({"products": 2}, ["image", "none"], 1) == {"fidelity": 4, "consistency": 2}


def judged(rows, a_first: bool, choice: str) -> JudgeRecord:
    return JudgeRecord(
        question="fidelity",
        repeat=1,
        a="image",
        b="none",
        rows=rows,
        a_first=a_first,
        choice=choice,
    )


def test_a_win_needs_the_same_arm_in_both_orders() -> None:
    (result,) = summarize(
        [
            judged((1,), True, "first"),  # image
            judged((1,), False, "second"),  # image again: a win
            judged((2,), True, "first"),  # image
            judged((2,), False, "first"),  # none: the orders disagree
            judged((3,), True, "tie"),
            judged((3,), False, "first"),  # none, but the other order tied
            judged((4,), True, "second"),  # only one order: not counted
        ]
    )
    assert (result.comparisons, result.a_wins, result.b_wins, result.ties) == (3, 1, 0, 2)
    assert result.opposite == 1
    assert (result.first_picks, result.answers) == (4, 5)


def test_the_winner_maps_back_from_the_position() -> None:
    assert judged((1,), True, "first").winner == "image"
    assert judged((1,), False, "first").winner == "none"
    assert judged((1,), False, "tie").winner == "tie"


# ---- estimates ------------------------------------------------------------------------


def unit(basis: str):
    def source(profile: str) -> CostEstimate:
        return CostEstimate(
            profile=profile, generator="g", inspector="i", rows=1, references=1,
            max_regenerations=0, concurrency=1, reframe=True, per_image=0.05,
            per_inspection=0.015, per_analysis=0.03, expected_attempts=1.0,
            inspected_share=1.0, headroom=0.0,
            basis={"image": basis, "inspection": basis, "rates": "assumed"},
        )  # fmt: skip

    return source


def test_arms_without_the_reference_cost_less_only_on_published_prices() -> None:
    settings = Settings(_env_file=None)
    published = prices("budget", settings, unit("published prices"))
    measured = prices("budget", settings, unit("measured, 40 images"))
    assert published.image_without_reference == pytest.approx(0.05 - 4800 * 8 / 1e6)
    assert measured.image_without_reference == measured.image == 0.05
    assert published.inspection(768) < published.inspection(1024) == 0.015
    assert published.judge(4) > published.judge(3) > 0


def test_the_reference_estimate_adds_every_call() -> None:
    p = Prices(0.05, 0.02, 0.015, 2.0, 0.03, 0.001, 0.002, {
        "image": "m", "inspection": "m", "judge": "j"})  # fmt: skip
    calls = judge_calls({"products": 3, "categories": 2}, ["image", "card", "none"], 1)
    estimate = reference_estimate({"image": 5, "card": 5, "none": 5}, calls, 2, "budget", p)
    assert calls == {"fidelity": 30, "consistency": 18}
    expected = 5 * 0.05 + 10 * 0.02 + 15 * 0.015 + 30 * 0.005 + 18 * 0.006 + 2 * 0.03
    assert estimate.total == pytest.approx(expected)
    assert estimate.recommended_cap >= estimate.total * 1.25


def test_the_recommended_cap_is_rounded_up_with_room() -> None:
    estimate = EvalEstimate("t", "budget", [EvalLine("x", 1, 2.0, "b")])
    assert estimate.recommended_cap == 3.0  # 2.50 rounded up, plus a step


def test_the_cost_cap_stops_every_later_call() -> None:
    from agentkit.llm import BudgetExceeded

    from shotwright.evals.calls import run_calls

    made: list[int] = []

    def call(n: int) -> None:
        if n == 3:
            raise BudgetExceeded("cap")  # a later, smaller call might still fit: don't try
        made.append(n)

    result = run_calls(range(1, 8), call, concurrency=1)
    assert made == [1, 2] and result.done == 2 and "cost cap" in (result.stopped or "")
