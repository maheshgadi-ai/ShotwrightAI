"""The judge: compares the style of two options, for the reference-comparison evaluation.

It runs on a different model from the inspector, and only in evaluations. It judges
lighting, camera angle, shadow and background, never objects or item colour. Each comparison
is asked twice with the options swapped, by the caller, to cancel position bias.
"""

from __future__ import annotations

from typing import ClassVar

from agentkit.llm import ImageInput, Message
from pydantic import BaseModel

from shotwright.agents.base import ShotwrightAgent, call_cost
from shotwright.schemas.evals import JudgeInput, Judgement, JudgeVerdict

EXPECTED_IMAGES = {"consistency": 4, "fidelity": 3}


class Judge(ShotwrightAgent[JudgeInput, JudgeVerdict]):
    name: ClassVar[str] = "judge"
    role: ClassVar[str] = "judge"
    prompt_file: ClassVar[str] = "judge"
    input_schema: ClassVar[type[BaseModel]] = JudgeInput
    output_schema: ClassVar[type[BaseModel]] = Judgement

    def render_input(self, data: JudgeInput) -> str:
        if data.question == "consistency":
            return (
                "Question: consistency. Photos 1 and 2 are the first pair; photos 3 and 4 "
                "are the second pair. Which pair looks more like one photo shoot?"
            )
        return (
            "Question: fidelity. Photo 1 is the reference. Which of photo 2 (first) and "
            "photo 3 (second) matches its lighting, camera angle, shadow and background "
            "more closely?"
        )

    def _run(self, data: JudgeInput) -> Judgement:
        expected = EXPECTED_IMAGES[data.question]
        if len(data.image_paths) != expected:
            raise ValueError(f"{data.question} needs {expected} images")
        images = [ImageInput.from_path(path) for path in data.image_paths]
        messages = [
            Message.system(self.system_prompt),
            Message.user(self.render_input(data), images=images),
        ]
        result = self.llm.structured_with_usage(
            messages, JudgeVerdict, trace_name=f"{self.name}.llm"
        )
        return Judgement(verdict=result.output, cost=call_cost(result))
