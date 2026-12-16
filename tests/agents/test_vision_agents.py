"""Style analyst (cached by image hash) and inspector: images attached, verdicts parsed."""

from __future__ import annotations

import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from fakes import CARD, chat, make_router, verdict
from shotwright.agents.inspector import Inspector
from shotwright.agents.style_analyst import StyleAnalyst
from shotwright.schemas import InspectorInput, InspectorVerdict, StyleCard
from shotwright.tools.style_cache import StyleCardCache, card_key


def _images(body) -> list:
    return [
        b
        for m in body["messages"]
        for b in m["content"]
        if isinstance(m["content"], list) and b.get("type") == "image"
    ]


def test_analyst_attaches_the_reference_and_caches_by_image_hash(
    tmp_path: Path, image_writer
) -> None:
    router, _, client = make_router(chats=(chat(CARD),))
    analyst = StyleAnalyst(router)
    cache = StyleCardCache(tmp_path / "cards")
    ref = image_writer(tmp_path / "ref.jpg")
    first = analyst.analyse("products", ref, cache)
    again = analyst.analyse("products", ref, cache)  # no queued response: must hit the cache
    assert first.card == again.card == StyleCard(**CARD)
    # Sonnet 5.5 at $2 / $10 per 1M: 3,000 in and 500 out, from the call's own usage
    assert first.cost.cost_usd == pytest.approx((3000 * 2 + 500 * 10) / 1e6)
    assert not first.cached
    assert again.cached and again.cost.cost_usd == 0
    assert len(client.messages.create.calls) == 1
    assert len(_images(client.messages.create.calls[0])) == 1


def test_a_different_image_or_model_is_analysed_again(tmp_path: Path, image_writer) -> None:
    data = image_writer(tmp_path / "a.jpg").read_bytes()
    assert card_key(data, "model-a\nprompt") != card_key(data, "model-b\nprompt")
    assert card_key(data, "m") != card_key(data + b"\0", "m")
    cache = StyleCardCache(tmp_path / "cards")
    (tmp_path / "cards").mkdir()
    (tmp_path / "cards" / "bad.json").write_text("{not json")
    assert cache.get("bad") is None


def test_inspector_sees_the_exact_prompt_card_and_photo(tmp_path: Path, image_writer) -> None:
    router, _, client = make_router(chats=(chat(verdict(no_text_or_logos="'500ml' lower left")),))
    photo = image_writer(tmp_path / "photo.png", "PNG")
    prompt = 'Two "lemons";  pure white.\n'
    result = Inspector(router).run(
        InspectorInput(prompt=prompt, style_card=StyleCard(**CARD), image_path=str(photo))
    )
    body = client.messages.create.calls[0]
    text = json.dumps(body)
    assert json.dumps(prompt)[1:-1] in text
    assert len(_images(body)) == 1
    assert body["model"] == "claude-sonnet-5-5"
    assert not result.verdict.passed
    assert result.verdict.failures() == [("no_text_or_logos", "'500ml' lower left")]
    assert result.cost.cost_usd == pytest.approx((3000 * 2 + 500 * 10) / 1e6)
    assert (result.cost.input_tokens, result.cost.output_tokens) == (3000, 500)


def test_each_concurrent_inspection_reports_its_own_cost(tmp_path: Path, image_writer) -> None:
    """Eight inspections at once on one router; each result carries its own call's cost."""
    replies = {n: chat(verdict(), output_tokens=100 * n) for n in range(1, 9)}

    def create(**body):
        n = int(json.dumps(body).split("<prompt>\\n")[1].split(" ")[0])
        time.sleep(0.01 * (9 - n))  # finish out of order
        return replies[n]

    router, _, client = make_router()
    client.messages.create = create
    photo = image_writer(tmp_path / "photo.png", "PNG")
    inspector = Inspector(router)

    def inspect(n: int):
        data = InspectorInput(
            prompt=f"{n} apples", style_card=StyleCard(**CARD), image_path=str(photo)
        )
        return n, inspector.run(data)

    with ThreadPoolExecutor(8) as pool:
        results = dict(pool.map(inspect, range(1, 9)))
    for n, result in results.items():
        assert result.cost.output_tokens == 100 * n
        assert result.cost.cost_usd == pytest.approx((3000 * 2 + 100 * n * 10) / 1e6)
    assert sum(r.cost.cost_usd for r in results.values()) == pytest.approx(router.usage.cost_usd)


def test_a_fail_verdict_never_passes_on_a_technicality() -> None:
    body = verdict()
    body["verdict"] = "fail"

    assert not InspectorVerdict.model_validate(body).passed
    body = verdict()
    body["missing_items"] = ["lime"]
    assert InspectorVerdict.model_validate(body).failures() == [("items_present", "missing: lime")]
