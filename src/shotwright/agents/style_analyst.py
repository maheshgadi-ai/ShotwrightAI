"""The style analyst: describes a reference photo's style once, as a style card.

Cards are cached by image hash (and the model and prompt that made them), so a reference is
analysed once however many runs use it. The card's light, angle, shadow and background guide
the inspector's style_match; in `card` reference mode they also go to the image model, after
the prompt and the style instruction, instead of the reference image.
"""

from __future__ import annotations

from pathlib import Path
from typing import ClassVar

from agentkit.llm import ImageInput, Message
from pydantic import BaseModel

from shotwright.agents.base import ShotwrightAgent, call_cost
from shotwright.schemas import StyleAnalysis, StyleAnalystInput, StyleCard
from shotwright.tools.style_cache import StyleCardCache, card_key


class StyleAnalyst(ShotwrightAgent[StyleAnalystInput, StyleCard]):
    name: ClassVar[str] = "style_analyst"
    role: ClassVar[str] = "style_analyst"
    prompt_file: ClassVar[str] = "style_analyst"
    input_schema: ClassVar[type[BaseModel]] = StyleAnalystInput
    output_schema: ClassVar[type[BaseModel]] = StyleAnalysis

    def render_input(self, data: StyleAnalystInput) -> str:
        return f"Reference photo for the {data.folder!r} folder. Describe its style."

    def _run(self, data: StyleAnalystInput) -> StyleAnalysis:
        image = ImageInput.from_path(data.image_path)
        messages = [
            Message.system(self.system_prompt),
            Message.user(self.render_input(data), images=[image]),
        ]
        result = self.llm.structured_with_usage(messages, StyleCard, trace_name=f"{self.name}.llm")
        return StyleAnalysis(card=result.output, cost=call_cost(result))

    def analyse(self, folder: str, image_path: Path, cache: StyleCardCache) -> StyleAnalysis:
        """The cached card for this image (costing nothing), or a new one (then cached)."""
        analyser = f"{self.router.resolve(self.role).label}\n{self.system_prompt}"
        key = card_key(image_path.read_bytes(), analyser)
        card = cache.get(key)
        if card is not None:
            return StyleAnalysis(card=card, cached=True)
        analysis = self.run(StyleAnalystInput(folder=folder, image_path=str(image_path)))
        cache.put(key, analysis.card)
        return analysis
