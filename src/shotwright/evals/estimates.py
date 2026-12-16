"""Cost estimates for the billed evaluations, shown before anything is billed.

Unit costs come from the run estimator (measured from earlier runs where there are enough,
else published prices and stated assumptions). An image made without the reference (the
`card` and `none` arms) is priced without the reference's assumed input tokens when prices
are published; a measured image cost already holds whatever the reference really cost, so
then every arm is priced at it (an overestimate). A smaller
inspection is priced with fewer image tokens. Judge calls use published prices and the
judge assumptions in generator.yaml.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field

from agentkit.config import IMAGE_CONFIG_PATH, load_image_config, load_models_config

from shotwright.config import Settings, load_cost_assumptions, profile_path, resolve_roles
from shotwright.llm.cost import CostEstimate, image_tokens
from shotwright.schemas.evals import Arm

HEADROOM = 1.25  # the recommended cap allows a quarter more than the estimate
CAP_STEP = 0.5

UnitSource = Callable[[str], CostEstimate]  # profile -> a one-row run estimate


@dataclass(frozen=True)
class EvalLine:
    item: str
    count: int
    unit: float
    basis: str

    @property
    def cost(self) -> float:
        return self.count * self.unit


@dataclass(frozen=True)
class EvalEstimate:
    title: str
    profile: str
    lines: list[EvalLine] = field(default_factory=list)

    @property
    def total(self) -> float:
        return sum(line.cost for line in self.lines)

    @property
    def recommended_cap(self) -> float:
        return math.ceil(round(self.total * HEADROOM / CAP_STEP, 9)) * CAP_STEP + CAP_STEP


@dataclass(frozen=True)
class Prices:
    """Per-call costs for one profile."""

    image: float
    image_without_reference: float
    inspection_1024: float
    inspector_input_per_mtok: float
    analysis: float
    judge_per_image: float
    judge_fixed: float
    basis: dict[str, str]

    def inspection(self, pixels: int) -> float:
        saved = image_tokens(1024) - image_tokens(pixels)
        return max(0.0, self.inspection_1024 - saved * self.inspector_input_per_mtok / 1e6)

    def judge(self, images: int) -> float:
        return self.judge_fixed + images * self.judge_per_image


def prices(profile: str, settings: Settings, unit: UnitSource) -> Prices:
    estimate = unit(profile)
    a = load_cost_assumptions()
    chat, generator = resolve_roles(profile, settings)
    models = load_models_config(settings.models_config_path or profile_path(profile))
    image_pricing = load_image_config(generator.model, path=IMAGE_CONFIG_PATH).pricing
    assert image_pricing is not None
    reference_part = a.reference_input_tokens * image_pricing.image_input_per_mtok / 1e6
    judge = models.price_for(chat["judge"].model)
    inspector = models.price_for(chat["inspector"].model)
    return Prices(
        image=estimate.per_image,
        image_without_reference=(
            estimate.per_image
            if estimate.basis["image"].startswith("measured")
            else max(0.0, estimate.per_image - reference_part)
        ),
        inspection_1024=estimate.per_inspection,
        inspector_input_per_mtok=inspector.input_per_mtok,
        analysis=estimate.per_analysis,
        judge_per_image=a.judge_image_tokens * judge.input_per_mtok / 1e6,
        judge_fixed=(
            a.judge_text_tokens * judge.input_per_mtok
            + a.judge_output_tokens * judge.output_per_mtok
        )
        / 1e6,
        basis={**estimate.basis, "judge": f"published prices ({chat['judge'].label})"},
    )


def judge_calls(rows_by_folder: dict[str, int], arms: list[Arm], repeats: int) -> dict[str, int]:
    """Judge calls, both orders counted: fidelity per row, consistency per consecutive pair."""
    pairs = len(arms) * (len(arms) - 1) // 2
    rows = sum(rows_by_folder.values())
    consecutive = sum(max(0, n - 1) for n in rows_by_folder.values())
    return {
        "fidelity": rows * pairs * repeats * 2,
        "consistency": consecutive * pairs * repeats * 2,
    }


def inspector_estimate(
    counts: dict[int, int], folders: int, profile: str, p: Prices
) -> EvalEstimate:
    """`counts`: images still to inspect at each size."""
    lines = [
        EvalLine(f"inspections at {size}px", n, p.inspection(size), p.basis["inspection"])
        for size, n in counts.items()
    ]
    lines.append(EvalLine("style cards (if not cached)", folders, p.analysis, "published prices"))
    return EvalEstimate("Checker accuracy: the inspector", profile, lines)


def reference_estimate(
    images: dict[Arm, int],
    calls: dict[str, int],
    folders: int,
    profile: str,
    p: Prices,
) -> EvalEstimate:
    """`images`: images still to make per arm; `calls`: judge calls still to make."""
    lines = []
    for arm, n in images.items():
        unit = p.image if arm == "image" else p.image_without_reference
        lines.append(EvalLine(f"images, {arm} arm", n, unit, p.basis["image"]))
    inspections = sum(images.values())
    basis = p.basis["inspection"]
    lines.append(EvalLine("inspections", inspections, p.inspection(1024), basis))
    lines.append(EvalLine("judge: fidelity", calls["fidelity"], p.judge(3), p.basis["judge"]))
    lines.append(EvalLine("judge: consistency", calls["consistency"], p.judge(4), p.basis["judge"]))
    lines.append(EvalLine("style cards (if not cached)", folders, p.analysis, "published prices"))
    return EvalEstimate("Does the reference help? (and object leaks per mode)", profile, lines)


def estimate_lines(estimate: EvalEstimate) -> list[str]:
    out = [f"{estimate.title} — profile {estimate.profile}"]
    for line in estimate.lines:
        out.append(
            f"  {line.item:<30} {line.count:>4} x ${line.unit:.4f} = ${line.cost:>7.4f}  "
            f"({line.basis})"
        )
    out.append(f"  {'total':<30} {'':>4}   {'':>7}   ${estimate.total:>7.4f}")
    out.append(f"  recommended --max-cost ${estimate.recommended_cap:.2f}")
    return out
