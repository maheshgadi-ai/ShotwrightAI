"""The judge (evaluations only) and the generator's `none` arm."""

from __future__ import annotations

import json

import pytest
from agentkit.testing import openai_response

from fakes import image, make_router
from shotwright.agents.generator import Generator
from shotwright.agents.judge import Judge
from shotwright.config import load_generator_spec
from shotwright.llm import build_image_provider
from shotwright.schemas.evals import JudgeInput
from shotwright.schemas.job import default_style_instruction


def judged(choice: str) -> object:
    """The judge's answer, as OpenAI returns structured output: a forced tool call."""
    body = {"reasoning": "Both soft upper-left light; one shadow is harder.", "choice": choice}
    call = ("call_1", "submit_judge_verdict", json.dumps(body))
    return openai_response(None, tool_calls=[call], input_tokens=3500, output_tokens=400)


def test_the_judge_sees_every_image_and_answers_by_position(tmp_path, image_writer) -> None:
    router, openai_client, _ = make_router(judged=(judged("second"),))
    paths = [str(image_writer(tmp_path / f"{i}.png", "PNG")) for i in range(3)]
    result = Judge(router).run(JudgeInput(question="fidelity", image_paths=paths))
    assert result.verdict.choice == "second"
    body = json.dumps(openai_client.responses.create.calls[0])
    assert body.count("data:image/png;base64") == 3
    assert "Question: fidelity" in body
    assert openai_client.responses.create.calls[0]["model"] == "gpt-6.1-terra"
    assert result.cost.cost_usd == pytest.approx((3500 * 1 + 400 * 5) / 1e6)


def test_a_question_needs_its_number_of_images(tmp_path, image_writer) -> None:
    router, openai_client, _ = make_router()
    paths = [str(image_writer(tmp_path / f"{i}.png", "PNG")) for i in range(3)]
    with pytest.raises(ValueError, match="consistency needs 4 images"):
        Judge(router).run(JudgeInput(question="consistency", image_paths=paths))
    assert openai_client.responses.create.calls == []


def test_the_judge_prompt_judges_style_only() -> None:
    from importlib.resources import files

    text = " ".join(files("shotwright.prompts").joinpath("judge.md").read_text().split())
    assert "Do not judge which objects appear" in text
    assert "what colour the items are" in text
    assert "never prefer a photo because it contains the reference's objects" in text
    assert "The order the options are shown in means nothing" in text


def test_the_none_arm_sends_no_reference_and_no_card(tmp_path, image_writer) -> None:
    router, client, _ = make_router(generated=(image(),))
    gen = Generator(
        build_image_provider(router, load_generator_spec("budget")),
        style_instruction=default_style_instruction(),
        size="1024x1024",
    )
    gen.generate("Two lemons.", image_writer(tmp_path / "ref.png", "PNG"), mode="none")
    (body,) = client.images.generate.calls
    assert body["prompt"] == "Two lemons.\n\n" + default_style_instruction()
    assert client.images.edit.calls == []
