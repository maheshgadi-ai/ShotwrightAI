"""The regeneration loop: code checks first and final, same prompt every attempt, skip after
the limit, resume without paying twice, and the cost cap."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from agentkit.llm import BudgetExceeded, LLMError
from agentkit.testing import image_response

from fakes import CARD, NoText, chat, image, make_router, verdict
from shotwright.agents.generator import Generator
from shotwright.agents.inspector import Inspector
from shotwright.agents.style_analyst import StyleAnalyst
from shotwright.config import load_generator_spec
from shotwright.llm import build_image_provider
from shotwright.orchestrator.costs import CostLedger, session_budget
from shotwright.orchestrator.row_pipeline import (
    RowPipeline,
    image_extension,
    prepare_style_cards,
)
from shotwright.schemas import PromptRow, StyleCard
from shotwright.tools import RunStore, load_job, read_prompt_csv, select_rows
from shotwright.tools.checks import TextHit
from shotwright.tools.style_cache import StyleCardCache

CSV = 'no,folder,file_name,prompt\n1,products,apples.png,"Red apples on a pure white background."\n'


@pytest.fixture
def run(make_job, tmp_path: Path):
    job_path = make_job(CSV, references={"products": "ref.png"})
    job = load_job(job_path)
    parsed, _ = read_prompt_csv(job.csv, job.columns)
    run_dir = tmp_path / "runs" / "r1"
    run_dir.mkdir(parents=True)
    store = RunStore.create(run_dir, job, parsed, select_rows(parsed.rows), profile="budget")
    return store, parsed.rows[0]


def pipeline(store: RunStore, *, images=(), chats=(), max_cost_usd=None, detector=None):
    router, openai_client, anthropic_client = make_router(
        images=images, chats=chats, max_cost_usd=max_cost_usd
    )
    job = store.job()
    provider = build_image_provider(router, load_generator_spec("budget"))
    pipe = RowPipeline(
        store=store,
        job=job,
        generator=Generator(provider, style_instruction=job.style_instruction, size=job.image.size),
        inspector=Inspector(router),
        style_cards={"products": StyleCard(**CARD)},
        ledger=CostLedger(store, router.usage),
        detector=detector or NoText(),
    )
    return pipe, openai_client, anthropic_client, router


def test_first_try_pass_goes_to_review(run) -> None:
    store, row = run
    pipe, _, _, router = pipeline(store, images=(image(),), chats=(chat(verdict()),))
    result = pipe.process(row)
    assert result.status == "needs_review"
    (attempt,) = result.attempts
    assert attempt.passed and attempt.image_file == "attempts/1-1.png"
    sources = {c.source for c in attempt.checks}
    assert sources == {"code", "inspector"}
    state = store.state
    assert state.spent_usd == pytest.approx(router.usage.cost_usd)
    assert attempt.inspection_cost_usd == pytest.approx(router.usage.by_role["inspector"].cost_usd)
    assert attempt.cost_usd == pytest.approx(router.usage.images.cost_usd)
    assert state.other_cost_usd == pytest.approx(0)


def test_code_failure_regenerates_without_asking_the_inspector(run) -> None:
    store, row = run
    pipe, _, chats, _ = pipeline(store, images=(image("crop"), image()), chats=(chat(verdict()),))
    result = pipe.process(row)
    assert result.status == "needs_review"
    first, second = result.attempts
    assert not first.passed and second.passed
    assert all(c.source == "code" for c in first.checks)
    assert "margin" in {c.name for c in first.checks if not c.passed}
    assert len(chats.messages.create.calls) == 1  # only the image that passed code


def test_every_attempt_sends_the_same_prompt_and_reference(run) -> None:
    store, row = run
    fail = chat(verdict(items_present="no apples"))
    pipe, images, _, _ = pipeline(store, images=(image(),) * 3, chats=(fail,) * 3)
    pipe.process(row)
    bodies = images.images.edit.calls
    assert len(bodies) == 3
    assert {b["prompt"] for b in bodies} == {bodies[0]["prompt"]}
    assert bodies[0]["prompt"].startswith(row.prompt + "\n\n")
    assert len({b["image"][0][1] for b in bodies}) == 1


def test_inspector_failures_exhaust_the_limit_then_skip_with_reasons(run) -> None:
    store, row = run
    fail = chat(verdict(no_text_or_logos="'A1' on the lid"))
    pipe, _, _, _ = pipeline(store, images=(image(),) * 3, chats=(fail,) * 3)
    result = pipe.process(row)
    assert result.status == "skipped"
    assert len(result.attempts) == 3  # 1 + max_regenerations (2)
    assert "no_text_or_logos: 'A1' on the lid" in result.skip_reason
    assert result.log_line.startswith("1 — SKIPPED (3 attempt(s) failed")


def test_code_wins_even_if_the_inspector_would_pass(run) -> None:
    store, row = run
    pipe, _, chats, _ = pipeline(store, images=(image("crop"),) * 3)  # no chat queued
    result = pipe.process(row)
    assert result.status == "skipped"
    assert len(chats.messages.create.calls) == 0
    assert "margin" in result.skip_reason


def test_a_failed_generation_call_uses_an_attempt(run) -> None:
    store, row = run
    pipe, _, _, _ = pipeline(
        store, images=(RuntimeError("boom"), image()), chats=(chat(verdict()),)
    )
    result = pipe.process(row)
    assert result.status == "needs_review"
    assert result.attempts[0].error.startswith("generation failed")
    assert result.attempts[0].image_file is None


def test_unusable_but_billed_images_are_counted(run) -> None:
    store, row = run
    broken = image_response(b"not an image", output_tokens=1770)
    broken.data[0].b64_json = "%%%"
    pipe, _, _, router = pipeline(store, images=(broken, image()), chats=(chat(verdict()),))
    pipe.process(row)
    assert store.state.spent_usd == pytest.approx(router.usage.cost_usd)


def test_resume_checks_a_saved_image_instead_of_paying_again(run) -> None:
    store, row = run
    pipe, _, _, _ = pipeline(store, images=(image(),), chats=(LLMError("inspector down"),))
    with pytest.raises(LLMError):
        pipe.process(row)
    saved = store.state.row(1)
    assert saved.status == "in_progress" and saved.attempts[-1].awaiting_checks

    resumed = RunStore.load(store.run_dir)
    pipe2, images, _, _ = pipeline(resumed, chats=(chat(verdict()),))  # no image queued
    result = pipe2.process(row)
    assert result.status == "needs_review"
    assert len(result.attempts) == 1 and images.images.edit.calls == []


def test_the_cost_cap_stops_the_row_where_it_is(run) -> None:
    store, row = run
    pipe, images, _, _ = pipeline(store, images=(image(),), max_cost_usd=0.10)
    with pytest.raises(BudgetExceeded):
        pipe.process(row)
    assert images.images.edit.calls == []  # refused before sending
    assert store.state.row(1).status == "in_progress"
    assert store.state.row(1).attempts == []


def test_session_budget_subtracts_earlier_spending(run) -> None:
    store, _ = run
    store.set_other_cost(1.25)
    assert session_budget(store.state) == pytest.approx(store.state.max_cost_usd - 1.25)


def test_style_cards_are_prepared_once_per_folder(run, tmp_path: Path) -> None:
    store, _ = run
    router, _, _ = make_router(chats=(chat(CARD),))
    cards = prepare_style_cards(
        StyleAnalyst(router),
        store,
        store.job(),
        [PromptRow(no=1, folder="products", file_name="a.png", prompt="p", line=2)],
        StyleCardCache(tmp_path / "cards"),
        CostLedger(store, router.usage),
    )
    assert cards == {"products": StyleCard(**CARD)}
    assert router.usage.cost_usd > 0
    assert store.state.analysis_cost_usd == {"products": pytest.approx(router.usage.cost_usd)}
    assert store.state.other_cost_usd == pytest.approx(0)


def test_image_extension_follows_the_bytes() -> None:
    assert image_extension(b"\x89PNG\r\n\x1a\nrest") == "png"
    assert image_extension(b"\xff\xd8\xff\xe0") == "jpg"
    assert image_extension(b"RIFF\0\0\0\0WEBPVP8 ") == "webp"
    assert image_extension(b"junk") == "bin"


class Speckles:
    """OCR that reads pear speckles as '01212' (weak) in the full-frame pass."""

    def detect(self, pixels):
        box = ((400.0, 400.0), (407.0, 400.0), (407.0, 430.0), (400.0, 430.0))
        return [TextHit("01212", 0.68, box)] if pixels.shape[0] == 1024 else []


def ruled(is_text: bool | None):
    body = verdict()
    if is_text is not None:
        body["suspect_rulings"] = [{"id": 1, "is_text": is_text, "detail": "speckled skin"}]
    return chat(body)


def test_a_suspect_ruled_not_text_passes_and_the_ruling_is_kept(run) -> None:
    store, row = run
    pipe, _, chats, _ = pipeline(
        store, images=(image(),), chats=(ruled(False),), detector=Speckles()
    )
    result = pipe.process(row)
    assert result.status == "needs_review"
    checks = {c.name: c for c in result.attempts[0].checks}
    assert checks["text"].passed and checks["text"].suspects[0].ruling is None
    ruling = checks["text_suspects"]
    assert ruling.source == "inspector" and ruling.passed
    assert (ruling.suspects[0].ruling, ruling.suspects[0].ruling_detail) == (
        "not_text",
        "speckled skin",
    )
    body = chats.messages.create.calls[0]
    text = json.dumps(body)
    assert "OCR read '01212' (confidence 0.68)" in text and "close-up: image 2" in text
    images = [
        b
        for m in body["messages"]
        if isinstance(m["content"], list)
        for b in m["content"]
        if b.get("type") == "image"
    ]
    assert len(images) == 2  # the photo and the close-up


def test_a_suspect_ruled_text_fails_the_attempt(run) -> None:
    store, row = run
    pipe, _, _, _ = pipeline(
        store, images=(image(), image()), chats=(ruled(True), ruled(False)), detector=Speckles()
    )
    result = pipe.process(row)
    assert result.status == "needs_review" and len(result.attempts) == 2
    first = {c.name: c for c in result.attempts[0].checks}
    assert not result.attempts[0].passed
    assert not first["text_suspects"].passed
    assert "1 of 1 suspect(s) are text" in first["text_suspects"].detail


def test_a_suspect_without_a_ruling_counts_as_text(run) -> None:
    store, row = run
    pipe, _, _, _ = pipeline(
        store, images=(image(),) * 3, chats=(ruled(None),) * 3, detector=Speckles()
    )
    result = pipe.process(row)
    assert result.status == "skipped"
    assert "no ruling given" in result.skip_reason


def test_no_suspects_means_no_suspect_check(run) -> None:
    store, row = run
    pipe, _, chats, _ = pipeline(store, images=(image(),), chats=(chat(verdict()),))
    result = pipe.process(row)
    assert "text_suspects" not in {c.name for c in result.attempts[0].checks}
    assert "Suspect text regions: none." in json.dumps(chats.messages.create.calls[0])
