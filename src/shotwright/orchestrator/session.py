"""Start a run, or continue one, holding its lock for the whole session."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from shotwright.agents.generator import Generator
from shotwright.agents.inspector import Inspector
from shotwright.agents.style_analyst import StyleAnalyst
from shotwright.config import Settings, resolve_roles
from shotwright.llm import build_image_provider, build_router
from shotwright.orchestrator.batch import BatchResult, BatchRunner, Components
from shotwright.orchestrator.costs import session_budget
from shotwright.schemas import JobConfig, PromptCsv, PromptRow
from shotwright.tools.paths import new_run_dir, prepare_output_root
from shotwright.tools.run_lock import RunLock
from shotwright.tools.run_store import RunStore

STYLE_CARDS_DIR = ".style-cards"  # in the output folder, shared by its runs

ComponentFactory = Callable[[Settings, str, JobConfig, float], Components]


def build_components(settings: Settings, profile: str, job: JobConfig, budget: float) -> Components:
    """Generator, inspector and style analyst on one router capped at `budget`."""
    _, generator_spec = resolve_roles(profile, settings)
    router = build_router(settings, profile=profile, max_cost_usd=budget)
    provider = build_image_provider(router, generator_spec)
    return Components(
        generator=Generator(provider, style_instruction=job.style_instruction, size=job.image.size),
        inspector=Inspector(router),
        analyst=StyleAnalyst(router),
        usage=router.usage,
    )


def create_run(
    job: JobConfig,
    csv: PromptCsv,
    rows: list[PromptRow],
    *,
    output_root: Path,
    profile: str,
    settings: Settings,
    max_cost_usd: float | None = None,
) -> RunStore:
    """A new run folder `<output>/<YYYYMMDD-HHMMSS>-<job>/` holding the selected rows."""
    chat, generator = resolve_roles(profile, settings)
    if max_cost_usd is not None:
        generation = job.generation.model_copy(update={"max_cost_usd": max_cost_usd})
        job = job.model_copy(update={"generation": generation})
    root = prepare_output_root(output_root)
    return RunStore.create(
        new_run_dir(root, job.slug),
        job,
        csv,
        rows,
        profile=profile,
        generator_model=f"{generator.label} ({generator.quality})",
        inspector_model=chat["inspector"].label,
    )


def run_session(
    run_dir: Path,
    *,
    settings: Settings,
    max_cost_usd: float | None = None,
    on_line: Callable[[str], None] = lambda _line: None,
    components: ComponentFactory | None = None,
    on_start: Callable[[BatchRunner], None] = lambda _runner: None,
) -> BatchResult:
    """Run (or resume) every unfinished row of a run. Raises `RunLocked` if another process
    holds the run."""
    with RunLock(run_dir):
        store = RunStore.load(run_dir)
        store.repair()
        if max_cost_usd is not None:
            store.set_max_cost(max_cost_usd)
        if not store.state.unfinished():
            store.set_run_status("completed")
            return BatchResult("completed")
        budget = session_budget(store.state)
        if budget <= 0:
            store.set_run_status("cost_capped")
            return BatchResult("cost_capped", ["the cost cap is already spent; raise --max-cost"])
        job = store.job()
        factory = components or build_components
        parts = factory(settings, store.state.profile, job, budget)
        runner = BatchRunner(
            store, parts, cache_dir=run_dir.parent / STYLE_CARDS_DIR, on_line=on_line
        )
        on_start(runner)
        return runner.run()
