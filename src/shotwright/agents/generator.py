"""The generator: one image per CSV row, from the prompt, the reference and the style instruction.

The CSV prompt is sent word for word and always comes first. After it, separated by a blank
line, come only the job's fixed style instruction and the reference, in one of two modes:

- `image` (default): the reference photo is sent as an input image (a style input).
- `card`: no image is sent. The reference's style card (light, angle, shadow, background;
  never its objects or their colours) follows the style instruction as text. Used when a
  reference's objects leak into the images.
- `none`: no reference at all, only the prompt and the style instruction. Used only by the
  evaluation that asks whether the reference helps.
"""

from __future__ import annotations

from pathlib import Path

from shotwright.llm import ImageProvider, ImageResult
from shotwright.schemas import StyleCard
from shotwright.schemas.evals import Arm

SEPARATOR = "\n\n"
CARD_HEADING = "The reference photo's style, described in words (there is no reference image):"


def compose_request_text(
    prompt: str, style_instruction: str, style_card: StyleCard | None = None
) -> str:
    """The text sent to the image model: the prompt, unchanged, then the style instruction,
    then (card mode only) the reference's style card."""
    text = f"{prompt}{SEPARATOR}{style_instruction}"
    if style_card is not None:
        text += f"{SEPARATOR}{CARD_HEADING}\n{style_card.style_text()}"
    return text


class Generator:
    """Wraps an `ImageProvider`; holds no model logic of its own."""

    name = "generator"

    def __init__(self, provider: ImageProvider, *, style_instruction: str, size: str) -> None:
        self.provider = provider
        self.style_instruction = style_instruction
        self.size = size

    def generate(
        self,
        prompt: str,
        reference: Path,
        *,
        mode: Arm = "image",
        style_card: StyleCard | None = None,
    ) -> ImageResult:
        """One image for one row. Raises `BudgetExceeded` or `LLMError` from the provider."""
        if mode == "card":
            if style_card is None:
                raise ValueError("card mode needs the reference's style card")
            text = compose_request_text(prompt, self.style_instruction, style_card)
            return self.provider.generate(text, [], size=self.size)
        text = compose_request_text(prompt, self.style_instruction)
        if mode == "none":
            return self.provider.generate(text, [], size=self.size)
        return self.provider.generate(text, [reference], size=self.size)
