"""Measured costs from earlier runs in an output folder, for the pre-run estimate.

Only runs made with the same generator (model and quality), the same inspector and the same
image size count, so a measurement always describes the batch being estimated. Failed
attempts that could have been reframed are counted apart, so an estimate with reframing on
treats them as inspections rather than failures. The cost per inspection is per inspector
call: an attempt whose normalized copy was inspected again holds two.
"""

from __future__ import annotations

from pathlib import Path

from pydantic import ValidationError

from shotwright.schemas import MeasuredCosts, RunState
from shotwright.tools.run_store import STATE_FILE


def measure_runs(
    output_root: Path, *, generator_model: str, inspector_model: str, image_size: str
) -> MeasuredCosts:
    images: list[float] = []
    inspections: list[tuple[float, int | None]] = []  # (cost, calls) per attempt
    judged = failed = inspected = inspected_failed = reframable = reframed = runs = 0
    if not output_root.is_dir():
        return MeasuredCosts()
    for state_file in sorted(output_root.glob(f"*/{STATE_FILE}")):
        try:
            state = RunState.model_validate_json(state_file.read_bytes())
        except (OSError, ValidationError):
            continue
        if (state.generator_model, state.inspector_model, state.image_size) != (
            generator_model,
            inspector_model,
            image_size,
        ):
            continue
        runs += 1
        for row in state.rows:
            for attempt in row.attempts:
                if attempt.image_file and attempt.cost_usd > 0:
                    images.append(attempt.cost_usd)
                if attempt.inspection_cost_usd > 0:
                    inspections.append((attempt.inspection_cost_usd, attempt.inspections))
                reframed += attempt.reframe is not None
                if attempt.passed is None:
                    continue
                judged += 1
                failed += not attempt.passed
                if attempt.inspection_cost_usd > 0:
                    inspected += 1
                    inspected_failed += not attempt.passed
                elif not attempt.passed and attempt.reframe is None and attempt.reframable:
                    reframable += 1
    calls = _inspection_calls(inspections)
    total = sum(cost for cost, _ in inspections)
    return MeasuredCosts(
        runs=runs,
        images=len(images),
        image_cost_usd=sum(images) / len(images) if images else 0.0,
        inspections=calls,
        inspection_cost_usd=total / calls if calls else 0.0,
        judged=judged,
        failed=failed,
        inspected=inspected,
        inspected_failed=inspected_failed,
        reframable=reframable,
        reframed=reframed,
    )


def _inspection_calls(inspections: list[tuple[float, int | None]]) -> int:
    """Inspector calls behind the attempts' costs. Older states don't count calls; for them
    the count is inferred from the cost against the typical (median) single call, so a
    normalized copy's second inspection isn't mistaken for one dearer call."""
    uncounted = sorted(cost for cost, calls in inspections if calls is None)
    typical = uncounted[len(uncounted) // 2] if uncounted else 0.0
    return sum(
        calls if calls is not None else max(1, round(cost / typical)) for cost, calls in inspections
    )
