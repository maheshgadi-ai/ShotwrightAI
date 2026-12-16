"""Inputs and outputs of the vision agents: the style card and the inspector's verdict.

Agent inputs carry image *paths*, never image bytes, so traces stay small.
"""

from __future__ import annotations

from typing import ClassVar, Literal

from pydantic import BaseModel, Field

from shotwright.schemas.run_state import TextSuspect


class StyleCard(BaseModel):
    """How a reference photo looks: what new images should match (never its objects)."""

    light_direction: str = Field(description="Where the key light comes from")
    light_softness: str = Field(description="Hard or soft light, and how diffuse")
    shadow: str = Field(description="Shadow shape, direction, softness and darkness")
    camera_angle: str = Field(description="Viewpoint and lens feel")
    background: str = Field(description="Background colour, tone and texture")
    colour_temperature: str = Field(
        description="Of the light and the background: warm, neutral or cool, and how strongly"
    )
    colour_rendering: str = Field(
        description="How the photo renders colour overall: white balance, contrast, "
        "exposure; never the colours of the objects in it"
    )
    framing: str = Field(description="Composition and how much of the frame the subject fills")
    summary: str = Field(
        description="One or two sentences on the style; no objects and no object colours"
    )

    # What new photos must match: light, angle, shadow, background. Never the reference's
    # objects or their colours: new photos show other products in their own true colours.
    STYLE_FIELDS: ClassVar[tuple[str, ...]] = (
        "light_direction",
        "light_softness",
        "shadow",
        "camera_angle",
        "background",
    )

    def style_text(self) -> str:
        """The fields new photos must match, as plain lines (`field: value`)."""
        return "\n".join(
            f"- {name.replace('_', ' ')}: {getattr(self, name)}" for name in self.STYLE_FIELDS
        )


class StyleAnalystInput(BaseModel):
    folder: str
    image_path: str


class Finding(BaseModel):
    passed: bool
    detail: str = Field(description="What was seen; specific, one or two sentences")


class InspectorInput(BaseModel):
    prompt: str = Field(description="The CSV prompt, exactly as written")
    style_card: StyleCard
    # The job's fixed style instruction: with the prompt, what item colours are judged by.
    style_instruction: str = ""
    image_path: str
    # Weak OCR hits the inspector must confirm or reject, one by one.
    text_suspects: list[TextSuspect] = Field(default_factory=list)


class SuspectRuling(BaseModel):
    """The inspector's ruling on one weak OCR hit."""

    id: int = Field(description="The suspect's id, as listed")
    is_text: bool = Field(
        description="True if the region shows real printing, writing, numbers or a logo; "
        "false if it is the item's natural texture, pattern, shading or reflection"
    )
    detail: str = Field(description="What the close-up shows; one sentence")


class ItemCount(BaseModel):
    """A number the prompt gives for some items, and how many the inspector found."""

    phrase: str = Field(
        description="The prompt's exact words that give the number, e.g. 'six fresh orange "
        "carrots' or 'a pack of 6 eggs'"
    )
    item: str = Field(description="What is counted, e.g. 'carrots'")
    asked: int = Field(ge=0, description="The number the prompt asks for")
    found: int = Field(ge=0, description="How many you can see in the photo")
    detail: str = Field(description="How you counted; one sentence")


INSPECTOR_FINDINGS = (
    "no_text_or_logos",
    "items_present",
    "no_extra_objects",
    "natural_colour",
    "style_match",
    "realistic",
)


class InspectorVerdict(BaseModel):
    """The inspector's judgement of one image, finding by finding."""

    no_text_or_logos: Finding
    items_present: Finding
    missing_items: list[str] = Field(description="Items the prompt names that are not visible")
    no_extra_objects: Finding
    natural_colour: Finding
    style_match: Finding
    realistic: Finding
    suspect_rulings: list[SuspectRuling] = Field(
        default_factory=list,
        description="One ruling per suspect text region listed, in order; empty if none",
    )
    counts: list[ItemCount] = Field(
        default_factory=list,
        description="One entry per number the prompt gives for items (two or more, or a "
        "pair or dozen); empty if it gives none",
    )
    verdict: Literal["pass", "fail"]

    def failures(self) -> list[tuple[str, str]]:
        """Every failed finding as (name, detail). A "fail" verdict with no failed finding
        is reported as such, so a verdict can never pass on a technicality."""
        found = [
            (name, getattr(self, name).detail)
            for name in INSPECTOR_FINDINGS
            if not getattr(self, name).passed
        ]
        if self.missing_items and not any(name == "items_present" for name, _ in found):
            found.append(("items_present", "missing: " + ", ".join(self.missing_items)))
        miscounted = any(c.found != c.asked for c in self.counts)
        if self.verdict == "fail" and not found and not miscounted:
            # A wrong count alone is judged in code, against the job's count tolerance.
            found.append(("verdict", "the inspector failed the image without a finding"))
        return found

    @property
    def passed(self) -> bool:
        return not self.failures()


class CallCost(BaseModel):
    """What one model call cost, from that call's own usage."""

    cost_usd: float = Field(default=0.0, ge=0)
    input_tokens: int = 0
    output_tokens: int = 0
    model: str = ""


class Inspection(BaseModel):
    """The inspector's verdict and the cost of the call that produced it."""

    verdict: InspectorVerdict
    cost: CallCost


class StyleAnalysis(BaseModel):
    """A style card and what it cost (nothing when it came from the cache)."""

    card: StyleCard
    cost: CallCost = Field(default_factory=CallCost)
    cached: bool = False
