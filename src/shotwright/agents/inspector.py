"""The inspector: judges what code can't (logos, items, extras, colour, style, realism).

It runs only on images that passed every code check, on a different provider than the
generator. It can fail an image; it can never pass one that code failed. Its output carries
the call's own cost, so each attempt records what its inspection cost.
"""

from __future__ import annotations

from typing import ClassVar

from agentkit.llm import ImageInput, Message
from PIL import Image
from pydantic import BaseModel

from shotwright.agents.base import ShotwrightAgent, call_cost
from shotwright.schemas import Inspection, InspectorInput, InspectorVerdict
from shotwright.tools.checks import closeup


class Inspector(ShotwrightAgent[InspectorInput, InspectorVerdict]):
    name: ClassVar[str] = "inspector"
    role: ClassVar[str] = "inspector"
    prompt_file: ClassVar[str] = "inspector"
    input_schema: ClassVar[type[BaseModel]] = InspectorInput
    output_schema: ClassVar[type[BaseModel]] = Inspection

    def render_input(self, data: InspectorInput) -> str:
        # Only the fields style_match judges: the card's colour and summary fields describe
        # the reference's own items, which must not steer the colour judgement.
        card = data.style_card.style_text()
        instruction = data.style_instruction or "(none)"
        text = (
            f"Prompt (exactly as written):\n<prompt>\n{data.prompt}\n</prompt>\n\n"
            f"Style instruction:\n{instruction}\n\n"
            f"Style card (lighting, camera angle, shadow, background):\n{card}\n\n"
            "The photo to inspect is the first image."
        )
        if not data.text_suspects:
            return text + "\n\nSuspect text regions: none."
        lines = [
            f"- id {s.id}: OCR read {s.text!r} (confidence {s.confidence:.2f}) in the box "
            f"left {s.box[0]}, top {s.box[1]}, right {s.box[2]}, bottom {s.box[3]}; "
            f"close-up: image {i + 2}"
            for i, s in enumerate(data.text_suspects)
        ]
        return text + "\n\nSuspect text regions (rule on every one):\n" + "\n".join(lines)

    def _run(self, data: InspectorInput) -> Inspection:
        image = ImageInput.from_path(data.image_path)
        closeups: list[ImageInput] = []
        if data.text_suspects:
            with Image.open(data.image_path) as photo:
                photo.load()
                closeups = [
                    ImageInput.from_bytes(closeup(photo, suspect.box))
                    for suspect in data.text_suspects
                ]
        messages = [
            Message.system(self.system_prompt),
            Message.user(self.render_input(data), images=[image, *closeups]),
        ]
        result = self.llm.structured_with_usage(
            messages, InspectorVerdict, trace_name=f"{self.name}.llm"
        )
        return Inspection(verdict=result.output, cost=call_cost(result))
