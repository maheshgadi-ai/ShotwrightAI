"""The CSV prompt reaches the image request word for word, with the reference attached."""

from __future__ import annotations

from pathlib import Path

import pytest

from fakes import image, make_router
from shotwright.agents.generator import Generator, compose_request_text
from shotwright.config import load_generator_spec
from shotwright.llm import build_image_provider
from shotwright.schemas.job import default_style_instruction

# Punctuation, quotes, Unicode, odd spacing and a trailing newline: none of it may change.
PROMPT = (
    'Three "Honeycrisp"-style apples, 70% of the frame;  on pure white —\n'
    "no props, café-style light. Ünïcödé ✓  \n"
)


def generator(tmp_path: Path, *responses):
    router, client, _ = make_router(images=responses)
    spec = load_generator_spec("budget")
    gen = Generator(
        build_image_provider(router, spec),
        style_instruction=default_style_instruction(),
        size="1024x1024",
    )
    return gen, client, router


def test_exact_prompt_reaches_the_image_request(tmp_path: Path, image_writer) -> None:
    gen, client, _ = generator(tmp_path, image())
    reference = image_writer(tmp_path / "ref.png", "PNG")
    gen.generate(PROMPT, reference)
    body = client.images.edit.calls[0]
    assert body["prompt"].startswith(PROMPT)
    assert body["prompt"] == PROMPT + "\n\n" + default_style_instruction()
    assert body["prompt"].count(PROMPT) == 1


def test_reference_model_size_quality_and_timeout_are_sent(tmp_path: Path, image_writer) -> None:
    gen, client, _ = generator(tmp_path, image())
    reference = image_writer(tmp_path / "ref.jpg", "JPEG")
    result = gen.generate("Red apples on pure white.", reference)
    body = client.images.edit.calls[0]
    assert len(body["image"]) == 1
    assert body["image"][0][1] == reference.read_bytes()
    assert body["model"] == "gpt-image-2.6-flare"
    assert (body["size"], body["quality"], body["timeout"]) == ("1024x1024", "medium", 180)
    # 1770 out x $30/M + 4800 image in x $8/M + 300 text in x $5/M
    assert result.cost_usd == pytest.approx((1770 * 30 + 4800 * 8 + 300 * 5) / 1e6)


def test_composition_only_appends() -> None:
    text = compose_request_text("a b", "style")
    assert text == "a b\n\nstyle"
