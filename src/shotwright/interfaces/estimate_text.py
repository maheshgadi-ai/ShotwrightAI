"""The pre-run cost estimate as text, shared by the CLI and the app."""

from __future__ import annotations

from pathlib import Path

from shotwright.config import Settings
from shotwright.llm.cost import CostEstimate, estimate_cost
from shotwright.schemas import JobConfig, MeasuredCosts
from shotwright.tools.measured import measure_runs


def estimate_for(
    job: JobConfig,
    *,
    rows: int,
    references: int,
    profile: str,
    settings: Settings,
    output_root: Path | None,
) -> CostEstimate:
    """The estimate for `rows`, using measured costs from earlier runs in `output_root`.

    Raises:
        ConfigurationError: If a model is unknown, deprecated, or has no price.
    """

    def measure(generator: str, inspector: str) -> MeasuredCosts:
        assert output_root is not None
        return measure_runs(
            output_root,
            generator_model=generator,
            inspector_model=inspector,
            image_size=job.image.size,
        )

    return estimate_cost(
        profile=profile,
        settings=settings,
        rows=rows,
        references=references,
        pixels=job.image.pixels,
        max_regenerations=job.generation.max_regenerations,
        concurrency=job.generation.concurrency,
        reframe=job.reframe.enabled,
        measure=measure if output_root is not None else None,
    )


def estimate_lines(estimate: CostEstimate) -> list[str]:
    e = estimate
    return [
        f"estimate:   profile {e.profile}: {e.generator}, inspector {e.inspector}",
        f"            per image ${e.per_image:.3f}, per inspection ${e.per_inspection:.3f}, "
        f"per reference analysis ${e.per_analysis:.3f}",
        f"            image cost: {e.basis.get('image', '?')}; inspection cost: "
        f"{e.basis.get('inspection', '?')}; failure rate: {e.basis.get('rates', '?')}",
        f"            {e.rows} rows x {e.expected_attempts:.2f} expected attempts "
        f"(up to {e.max_regenerations + 1}; reframing {'on' if e.reframe else 'off'}); "
        f"{e.references} reference(s)",
        f"            expected ${e.expected:.2f}; worst case ${e.worst:.2f}; "
        f"in-flight holds ${e.headroom:.2f} ({e.concurrency} at a time)",
        f"max cost:   use --max-cost {e.recommended_cap:.2f} "
        f"(covers every regeneration: {e.guaranteed_cap:.2f})",
    ]


def cap_warning(estimate: CostEstimate, cap: float) -> str | None:
    """A warning when `cap` is below the recommended `--max-cost`, else None."""
    if cap >= estimate.recommended_cap:
        return None
    fits = estimate.rows_within(cap)
    return (
        f"WARNING [cost] the cap ${cap:.2f} is below the ${estimate.recommended_cap:.2f} this "
        f"batch needs: about {fits} of {estimate.rows} rows will fit before the run stops. "
        f"Raise generation.max_cost_usd or pass --max-cost {estimate.recommended_cap:.2f}."
    )
