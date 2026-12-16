"""Counts: a loose group may be off by the tolerance (a note); a sold count must be exact."""

from __future__ import annotations

import pytest

from fakes import verdict
from shotwright.schemas import InspectorVerdict, ItemCount
from shotwright.tools.verdicts import is_sold_count, judge_counts

CARROTS = (
    "A bunch of six fresh orange carrots with their green leafy tops, laid diagonally on a pure "
    "white background."
)
EGGS = "A pack of 6 brown eggs in a plain carton on a pure white background."


def count(phrase: str, asked: int, found: int, item: str = "items") -> ItemCount:
    return ItemCount(phrase=phrase, item=item, asked=asked, found=found, detail="counted")


@pytest.mark.parametrize(
    "phrase",
    [
        "six fresh orange carrots",
        "Five glossy red tomatoes",
        "three whole red apples",
        "12 walnuts",
    ],
)
def test_loose_groups(phrase: str) -> None:
    assert not is_sold_count(phrase, f"{phrase} on a pure white background.")


@pytest.mark.parametrize(
    "phrase",
    [
        "a pack of 6 brown eggs",
        "a dozen eggs",
        "a pair of pears",
        "two bottles of milk",
        "three glass jars of jam",
        "a 4-pack of yogurt",
        "a six-pack of sparkling water",
        "a box of 12 tea bags",
    ],
)
def test_sold_counts(phrase: str) -> None:
    assert is_sold_count(phrase, f"{phrase} on a pure white background.")


def test_a_phrase_not_in_the_prompt_is_treated_strictly() -> None:
    assert is_sold_count("six carrots", CARROTS)  # the prompt says "six fresh orange carrots"


def test_a_loose_count_off_by_one_is_a_note_and_the_count_found_is_reported() -> None:
    result = judge_counts([count("six fresh orange carrots", 6, 7, "carrots")], CARROTS, 1)
    assert result.passed and result.source == "inspector"
    assert result.detail == "carrots: found 7, asked 6 (loose, within 1): note"


def test_a_loose_count_off_by_more_than_the_tolerance_fails() -> None:
    result = judge_counts([count("six fresh orange carrots", 6, 8, "carrots")], CARROTS, 1)
    assert not result.passed and "found 8, asked 6" in result.detail


def test_tolerance_zero_makes_loose_counts_exact() -> None:
    assert not judge_counts([count("six fresh orange carrots", 6, 7)], CARROTS, 0).passed


def test_a_sold_count_must_be_exact() -> None:
    result = judge_counts([count("A pack of 6 brown eggs", 6, 7, "eggs")], EGGS, 1)
    assert not result.passed
    assert result.detail == "eggs: found 7, asked 6 (sold, exact): FAIL"
    assert judge_counts([count("A pack of 6 brown eggs", 6, 6, "eggs")], EGGS, 1).passed


def test_no_counts_is_not_applicable() -> None:
    result = judge_counts([], CARROTS, 1)
    assert result.passed and not result.applicable


def test_a_fail_verdict_explained_only_by_a_count_is_left_to_the_count_rule() -> None:
    body = verdict()
    body["verdict"] = "fail"
    body["counts"] = [count("six fresh orange carrots", 6, 7).model_dump()]
    assert InspectorVerdict.model_validate(body).passed
    body["counts"] = []  # a fail with no reason at all still fails
    assert not InspectorVerdict.model_validate(body).passed


def test_verdicts_saved_before_counts_existed_still_load() -> None:
    assert InspectorVerdict.model_validate(verdict()).counts == []
