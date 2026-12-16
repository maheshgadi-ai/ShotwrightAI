"""The estimate switches to measured costs once earlier runs have enough samples."""

from __future__ import annotations

from pathlib import Path

import pytest

from fakes import StubGenerator, StubInspector, stub_components
from shotwright.config import Settings
from shotwright.interfaces.estimate_text import estimate_for, estimate_lines
from shotwright.orchestrator.batch import BatchRunner
from shotwright.orchestrator.session import create_run
from shotwright.tools import RunStore, load_job, read_prompt_csv, select_rows
from shotwright.tools.measured import measure_runs

BUDGET = ("openai:gpt-image-2.6-flare (medium)", "anthropic:claude-sonnet-5-5")


def finished_run(make_job, root: Path, rows: int, *, fail_every: int = 0) -> None:
    lines = ["no,folder,file_name,prompt"]
    prompts = [f"Item {n} on a pure white background." for n in range(1, rows + 1)]
    lines += [f'{n},products,i{n}.jpg,"{p}"' for n, p in enumerate(prompts, 1)]
    job = load_job(make_job("\n".join(lines) + "\n", references={"products": "ref.png"}))
    parsed, _ = read_prompt_csv(job.csv, job.columns)
    store = create_run(
        job,
        parsed,
        select_rows(parsed.rows),
        output_root=root,
        profile="budget",
        settings=Settings(_env_file=None),
    )
    plan = {
        p: ["crop", "good"] for i, p in enumerate(prompts) if fail_every and i % fail_every == 0
    }
    parts = stub_components(StubGenerator(plan=plan, cost=0.04), StubInspector(cost=0.02))
    BatchRunner(store, parts, cache_dir=root / ".cards").run()


def test_measurements_come_from_matching_runs_only(make_job, tmp_path: Path) -> None:
    root = tmp_path / "out"
    finished_run(make_job, root, 4, fail_every=2)  # rows 1 and 3 fail once on margin
    m = measure_runs(
        root, generator_model=BUDGET[0], inspector_model=BUDGET[1], image_size="1024x1024"
    )
    assert (m.runs, m.images, m.inspections, m.judged) == (1, 6, 4, 6)
    assert m.image_cost_usd == pytest.approx(0.04)
    assert m.inspection_cost_usd == pytest.approx(0.02)
    assert m.failure_rate == pytest.approx(2 / 6)
    assert m.inspected_share == pytest.approx(4 / 6)
    other = measure_runs(
        root,
        generator_model="openai:gpt-image-2.6-sunburst (high)",
        inspector_model=BUDGET[1],
        image_size="1024x1024",
    )
    assert other.runs == 0
    assert (
        measure_runs(
            tmp_path / "missing", generator_model="x", inspector_model="y", image_size="1024x1024"
        ).runs
        == 0
    )


def test_estimate_uses_measurements_once_there_are_enough(make_job, tmp_path: Path) -> None:
    root = tmp_path / "out"
    job = load_job(make_job())
    settings = Settings(_env_file=None)
    before = estimate_for(
        job, rows=10, references=1, profile="budget", settings=settings, output_root=root
    )
    assert before.basis["image"] == "published prices"
    finished_run(make_job, root, 3)  # 3 images: too few
    few = estimate_for(
        job, rows=10, references=1, profile="budget", settings=settings, output_root=root
    )
    assert few.per_image == pytest.approx(before.per_image)
    finished_run(make_job, root, 24)  # 27 images, 27 inspections, 27 judged attempts
    after = estimate_for(
        job, rows=10, references=1, profile="budget", settings=settings, output_root=root
    )
    assert after.per_image == pytest.approx(0.04)
    assert after.per_inspection == pytest.approx(0.02)
    assert after.expected_attempts == pytest.approx(1.0)  # nothing failed
    assert after.basis == {
        "image": "measured, 27 images",
        "inspection": "measured, 27 inspections",
        "rates": "measured, 27 attempts",
    }
    assert "image cost: measured, 27 images" in "\n".join(estimate_lines(after))


def _edit_costs(run_dir: Path, costs: list[float], calls: list[int | None]) -> None:
    store = RunStore.load(run_dir)

    def change(state) -> None:
        attempts = [a for r in state.rows for a in r.attempts if a.inspection_cost_usd > 0]
        for attempt, cost, count in zip(attempts, costs, calls, strict=True):
            attempt.inspection_cost_usd, attempt.inspections = cost, count

    store.edit(change)


def test_inspection_cost_is_per_call_not_per_attempt(make_job, tmp_path: Path) -> None:
    """A normalized copy inspected again puts two calls on one attempt."""
    root = tmp_path / "out"
    finished_run(make_job, root, 4)
    run_dir = next(root.glob("*/state.json")).parent
    _edit_costs(run_dir, [0.02, 0.02, 0.04, 0.02], [1, 1, 2, 1])
    m = measure_runs(
        root, generator_model=BUDGET[0], inspector_model=BUDGET[1], image_size="1024x1024"
    )
    assert m.inspections == 5 and m.inspection_cost_usd == pytest.approx(0.02)


def test_calls_are_inferred_for_states_that_did_not_count_them(make_job, tmp_path: Path) -> None:
    root = tmp_path / "out"
    finished_run(make_job, root, 4)
    run_dir = next(root.glob("*/state.json")).parent
    _edit_costs(run_dir, [0.0126, 0.0273, 0.0125, 0.0128], [None] * 4)
    m = measure_runs(
        root, generator_model=BUDGET[0], inspector_model=BUDGET[1], image_size="1024x1024"
    )
    assert m.inspections == 5
    assert m.inspection_cost_usd == pytest.approx(0.0652 / 5)
