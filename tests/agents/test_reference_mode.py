"""Reference modes, and what the inspector's style_match may judge.

`image` sends the reference photo with the request. `card` sends no photo: the style card's
lighting, shadow, angle and background fields go as text after the prompt and the style
instruction. The inspector sees only those card fields, so item colour can't leak into
style_match; colour is natural_colour's, judged against the prompt and the instruction.
"""

from __future__ import annotations

import json
from importlib.resources import files

import pytest

from fakes import CARD, chat, image, make_router, verdict
from shotwright.agents.generator import CARD_HEADING, Generator, compose_request_text
from shotwright.agents.inspector import Inspector
from shotwright.config import load_generator_spec
from shotwright.llm import build_image_provider
from shotwright.schemas import InspectorInput, StyleCard
from shotwright.schemas.job import default_style_instruction

PROMPT = 'South Indian filter coffee in a steel "davara" set;  pure white.\n'
# Colour words that describe the reference's items, never the light: these must not reach
# the image model in card mode, nor the inspector's style card.
DAIRY_CARD = {
    **CARD,
    "colour_temperature": "warm, earthy",
    "colour_rendering": "muted, all-white dairy",
    "framing": "a milk pouch centred",
    "summary": "A milk pouch and curd cup, muted earthy tones.",
}


def generator(*, edits=(), generated=()):
    router, client, _ = make_router(images=edits, generated=generated)
    gen = Generator(
        build_image_provider(router, load_generator_spec("budget")),
        style_instruction=default_style_instruction(),
        size="1024x1024",
    )
    return gen, client


def test_card_mode_sends_no_image_and_the_prompt_first_word_for_word(tmp_path, image_writer):
    gen, client = generator(generated=(image(),))
    reference = image_writer(tmp_path / "ref.png", "PNG")
    gen.generate(PROMPT, reference, mode="card", style_card=StyleCard(**DAIRY_CARD))
    assert client.images.edit.calls == []
    (body,) = client.images.generate.calls
    assert "image" not in body
    sent = body["prompt"]
    assert sent.startswith(PROMPT + "\n\n" + default_style_instruction() + "\n\n" + CARD_HEADING)
    assert sent.count(PROMPT) == 1
    for field in ("light_direction", "light_softness", "shadow", "camera_angle", "background"):
        assert f"- {field.replace('_', ' ')}: {DAIRY_CARD[field]}" in sent
    for leak in ("milk pouch", "muted", "earthy", "all-white dairy"):
        assert leak not in sent


def test_image_mode_still_attaches_the_reference(tmp_path, image_writer):
    gen, client = generator(edits=(image(),))
    reference = image_writer(tmp_path / "ref.png", "PNG")
    gen.generate(PROMPT, reference, mode="image", style_card=StyleCard(**DAIRY_CARD))
    (body,) = client.images.edit.calls
    assert body["image"][0][1] == reference.read_bytes()
    assert body["prompt"] == PROMPT + "\n\n" + default_style_instruction()  # no card text
    assert client.images.generate.calls == []


def test_card_mode_without_a_card_is_refused(tmp_path):
    gen, client = generator()
    with pytest.raises(ValueError, match="style card"):
        gen.generate(PROMPT, tmp_path / "ref.png", mode="card")
    assert client.images.generate.calls == [] and client.images.edit.calls == []


def test_card_text_is_only_appended():
    text = compose_request_text("a b", "style", StyleCard(**CARD))
    assert text.startswith("a b\n\nstyle\n\n" + CARD_HEADING + "\n")


def test_the_inspector_sees_no_item_colour_from_the_card(tmp_path, image_writer):
    router, _, client = make_router(chats=(chat(verdict()),))
    photo = image_writer(tmp_path / "photo.png", "PNG")
    Inspector(router).run(
        InspectorInput(
            prompt=PROMPT,
            style_card=StyleCard(**DAIRY_CARD),
            image_path=str(photo),
            style_instruction=default_style_instruction(),
        )
    )
    sent = json.dumps(client.messages.create.calls[0]["messages"])
    for leak in ("muted", "earthy", "all-white dairy", "milk pouch"):
        assert leak not in sent
    assert json.dumps(default_style_instruction())[1:-1] in sent
    assert DAIRY_CARD["light_direction"] in sent and DAIRY_CARD["background"] in sent


def prompt_text(name: str) -> str:
    return " ".join(files("shotwright.prompts").joinpath(name).read_text().split())


def test_the_inspector_prompt_scopes_style_match_and_natural_colour():
    text = prompt_text("inspector.md")
    style = text[text.index("**style_match**") : text.index("**realistic**")]
    assert "only the lighting (direction and softness), camera angle, shadow and background" in (
        style
    )
    assert "Never fail this finding for the items' colours, saturation or vividness" in style
    colour = text[text.index("**natural_colour**") : text.index("**style_match**")]
    assert "judged against the prompt and the style instruction" in colour
    assert "Never judge item colour against the style card or the reference" in colour


def test_the_analyst_never_describes_object_colours():
    text = prompt_text("style_analyst.md")
    assert "colour_rendering" in text
    assert "do not describe their colours in any field, including the summary" in text
    assert "saturation" not in text


def test_the_style_card_has_no_saturation_field():
    assert "saturation" not in StyleCard.model_fields
    assert "colour_rendering" in StyleCard.model_fields
    assert StyleCard.STYLE_FIELDS == (
        "light_direction",
        "light_softness",
        "shadow",
        "camera_angle",
        "background",
    )


def test_the_card_field_descriptions_exclude_object_colour():
    doc = StyleCard.model_fields["colour_rendering"].description or ""
    assert "never the colours of the objects" in doc
