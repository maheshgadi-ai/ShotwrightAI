"""The pre-run estimate: prices from config, expected regenerations, the cap a batch needs."""

from __future__ import annotations

import pytest

from shotwright.config import Settings, load_cost_assumptions
from shotwright.llm.cost import estimate_cost, image_tokens


def estimate(profile: str = "budget", **kw):
    args = dict(rows=12, references=2, pixels=1024, max_regenerations=2, concurrency=3)
    return estimate_cost(profile=profile, settings=Settings(_env_file=None), **{**args, **kw})


def test_per_call_costs_follow_published_token_prices() -> None:
    e = estimate()
    # flare, medium: 1770 out x $30/M + 4800 image in x $8/M + 300 text in x $5/M
    assert e.per_image == pytest.approx((1770 * 30 + 4800 * 8 + 300 * 5) / 1e6)
    # Sonnet 5.5 ($2 / $10): (1369 image + 1800 text) in, 2500 out
    assert e.per_inspection == pytest.approx(((1369 + 1800) * 2 + 2500 * 10) / 1e6)
    assert image_tokens(1024) == 1369


def test_expected_attempts_count_regenerations() -> None:
    assert estimate(max_regenerations=0).expected_attempts == 1
    assert estimate(max_regenerations=2).expected_attempts == pytest.approx(1 + 0.35 + 0.35**2)


def test_recommended_cap_covers_expected_spend_and_in_flight_holds() -> None:
    e = estimate()
    assert e.headroom >= 3 * 0.30  # three image reserves (0.25 + 0.05 per reference)
    assert e.recommended_cap >= e.expected + e.headroom
    assert e.recommended_cap - (e.expected + e.headroom) < 0.5
    assert e.guaranteed_cap >= e.worst + e.headroom > e.recommended_cap
    assert e.recommended_cap % 0.5 == 0


def test_rows_within_a_cap() -> None:
    e = estimate()
    assert e.rows_within(e.recommended_cap) == 12
    assert e.rows_within(e.headroom) == 0
    assert 0 < e.rows_within(2.0) < 12
    assert e.rows_within(1000) == 12


def test_default_profile_costs_more_per_image() -> None:
    assert estimate("default").per_image > estimate().per_image


def test_output_tokens_scale_with_area() -> None:
    a = load_cost_assumptions()
    assert a.output_tokens("medium", 512) == round(1770 / 4)
