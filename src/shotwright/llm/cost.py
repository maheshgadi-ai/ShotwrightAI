"""Pre-run cost estimate, and the `--max-cost` a batch needs.

Per row, an image costs output tokens (by quality and size) plus the reference and prompt
as input; an inspection costs one image plus text in, and the verdict (with thinking) out.
With a first-try failure rate f and R regenerations, a row expects 1 + f + ... + f^R
attempts and at worst R + 1. The cap also needs headroom for the holds the library places
on calls in flight: each image call reserves its fixed amount and each vision call its
worst case, `concurrency` at a time.

Once earlier runs with the same models and image size have enough samples, their measured
mean costs per image and per inspection, and their failure and inspection rates, replace
the assumptions. Reframing happens inside an attempt and costs nothing itself: with it on,
a measured failure that could have been reframed counts as an inspection instead, failing
at the measured inspector failure rate.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field

from agentkit.config import (
    IMAGE_CONFIG_PATH,
    ConfigurationError,
    load_image_config,
    load_models_config,
)

from shotwright.config import (
    CostAssumptions,
    Settings,
    load_cost_assumptions,
    profile_path,
    resolve_roles,
)
from shotwright.schemas import MeasuredCosts

ANTHROPIC_MAX_IMAGE_TOKENS = 4_784  # the library's per-image budget hold on Anthropic
CAP_STEP = 0.5  # recommended caps are rounded up to this
MIN_MEASURED_CALLS = 5  # images (or inspections) before a measured mean is used
MIN_MEASURED_ATTEMPTS = 20  # judged attempts before measured rates are used

# (generator label, inspector label) -> what earlier runs measured
Measure = Callable[[str, str], MeasuredCosts]


def image_tokens(pixels: int) -> int:
    """Anthropic vision tokens for a square image: ceil(w/28) x ceil(h/28)."""
    return math.ceil(pixels / 28) ** 2


@dataclass(frozen=True)
class CostEstimate:
    profile: str
    generator: str
    inspector: str
    rows: int
    references: int
    max_regenerations: int
    concurrency: int
    reframe: bool
    per_image: float
    per_inspection: float
    per_analysis: float
    expected_attempts: float
    inspected_share: float
    headroom: float
    basis: dict[str, str] = field(default_factory=dict)  # where each figure came from

    @property
    def per_row_expected(self) -> float:
        return self.expected_attempts * (
            self.per_image + self.inspected_share * self.per_inspection
        )

    @property
    def per_row_worst(self) -> float:
        return (self.max_regenerations + 1) * (self.per_image + self.per_inspection)

    @property
    def analyses(self) -> float:
        return self.references * self.per_analysis

    @property
    def expected(self) -> float:
        return self.rows * self.per_row_expected + self.analyses

    @property
    def worst(self) -> float:
        return self.rows * self.per_row_worst + self.analyses

    @property
    def recommended_cap(self) -> float:
        """Expected spending plus in-flight holds, rounded up: the `--max-cost` to use."""
        return _round_up(self.expected + self.headroom)

    @property
    def guaranteed_cap(self) -> float:
        """Enough even if every row uses every regeneration."""
        return _round_up(self.worst + self.headroom)

    def rows_within(self, cap: float) -> int:
        """Rows a cap is expected to cover, in order (at expected regenerations)."""
        room = cap - self.headroom - self.analyses
        if room <= 0:
            return 0
        return min(self.rows, math.floor(room / self.per_row_expected))


def estimate_cost(
    *,
    profile: str,
    settings: Settings,
    rows: int,
    references: int,
    pixels: int,
    max_regenerations: int,
    concurrency: int,
    reframe: bool = True,
    assumptions: CostAssumptions | None = None,
    measure: Measure | None = None,
) -> CostEstimate:
    """Estimate a batch from the profile's models, their prices and `assumptions`, or from
    earlier runs' measurements where `measure` finds enough of them.

    Raises:
        ConfigurationError: If a model is unknown, deprecated, or has no price.
    """
    a = assumptions or load_cost_assumptions()
    chat, generator = resolve_roles(profile, settings)
    image_config = load_image_config(generator.model, path=IMAGE_CONFIG_PATH)
    prices = image_config.pricing
    models = load_models_config(settings.models_config_path or profile_path(profile))
    inspector_price = models.price_for(chat["inspector"].model)
    analyst_price = models.price_for(chat["style_analyst"].model)
    if prices is None or not inspector_price.known or not analyst_price.known:
        raise ConfigurationError(f"Profile {profile!r} has a model without a known price")

    per_image = (
        a.output_tokens(generator.quality, pixels) * prices.image_output_per_mtok
        + a.reference_input_tokens * prices.image_input_per_mtok
        + a.prompt_text_tokens * prices.text_input_per_mtok
    ) / 1e6
    per_inspection = (
        (image_tokens(pixels) + a.inspector_text_tokens) * inspector_price.input_per_mtok
        + a.inspector_output_tokens * inspector_price.output_per_mtok
    ) / 1e6
    per_analysis = (
        (ANTHROPIC_MAX_IMAGE_TOKENS + a.analyst_text_tokens) * analyst_price.input_per_mtok
        + a.analyst_output_tokens * analyst_price.output_per_mtok
    ) / 1e6
    inspector_max_tokens = chat["inspector"].max_tokens or 4000
    inspector_hold = (
        (ANTHROPIC_MAX_IMAGE_TOKENS + 2 * a.inspector_text_tokens) * inspector_price.input_per_mtok
        + inspector_max_tokens * inspector_price.output_per_mtok
    ) / 1e6
    f, share = a.first_try_failure_rate, a.code_pass_rate
    generator_label = f"{generator.label} ({generator.quality})"
    basis = {"image": "published prices", "inspection": "published prices", "rates": "assumed"}
    m = measure(generator_label, chat["inspector"].label) if measure else MeasuredCosts()
    if m.images >= MIN_MEASURED_CALLS:
        per_image, basis["image"] = m.image_cost_usd, f"measured, {m.images} images"
    if m.inspections >= MIN_MEASURED_CALLS:
        per_inspection = m.inspection_cost_usd
        basis["inspection"] = f"measured, {m.inspections} inspections"
    if m.judged >= MIN_MEASURED_ATTEMPTS:
        p_inspector = a.inspector_failure_rate
        if m.inspected >= MIN_MEASURED_CALLS:
            p_inspector = m.inspected_failed / m.inspected
        measured_f, share = m.rates(reframe=reframe, inspector_failure_rate=p_inspector)
        f = min(measured_f, 0.95)
        basis["rates"] = f"measured, {m.judged} attempts"
        if reframe and m.reframable:
            basis["rates"] += f" ({m.reframable} reframable failures counted as inspections)"
    return CostEstimate(
        profile=profile,
        generator=generator_label,
        inspector=chat["inspector"].label,
        rows=rows,
        references=references,
        max_regenerations=max_regenerations,
        concurrency=concurrency,
        reframe=reframe,
        per_image=per_image,
        per_inspection=per_inspection,
        per_analysis=per_analysis,
        expected_attempts=sum(f**k for k in range(max_regenerations + 1)),
        inspected_share=share,
        headroom=concurrency * (image_config.reserve_for(1) + inspector_hold),
        basis=basis,
    )


def _round_up(value: float) -> float:
    return math.ceil(round(value / CAP_STEP, 9)) * CAP_STEP
