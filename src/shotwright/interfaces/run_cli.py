"""`shotwright run | resume | status`, and the helpers the other run commands share."""

from __future__ import annotations

from enum import StrEnum
from pathlib import Path
from typing import Annotated

import typer
from agentkit.config import ConfigurationError

from shotwright.config import PROFILES, get_settings
from shotwright.interfaces.estimate_text import cap_warning, estimate_for, estimate_lines
from shotwright.orchestrator.session import create_run, run_session
from shotwright.tools import (
    JobConfigError,
    OutputPathError,
    RunStateError,
    RunStore,
    check_output_root,
    load_job,
    select_rows,
    validate_job,
)
from shotwright.tools.run_lock import RunLocked
from shotwright.tools.run_log import run_log_lines

RunDir = Annotated[Path, typer.Argument(help="The run folder.")]


class ReferenceModeOption(StrEnum):
    image = "image"
    card = "card"


Yes = Annotated[bool, typer.Option("--yes", "-y", help="Start without asking.")]
MaxCost = Annotated[
    float | None, typer.Option("--max-cost", min=0.01, help="Cost cap for the whole run (USD).")
]


def fail(message: str, code: int = 2) -> typer.Exit:
    typer.echo(f"Error: {message}", err=True)
    return typer.Exit(code=code)


def run(
    job_file: Annotated[Path, typer.Argument(help="Path to job.yaml.")],
    from_no: Annotated[int | None, typer.Option("--from", help="First row no.")] = None,
    to_no: Annotated[int | None, typer.Option("--to", help="Last row no.")] = None,
    output: Annotated[Path | None, typer.Option("--output", help="Output folder.")] = None,
    profile: Annotated[
        str | None, typer.Option(help=f"{' | '.join(PROFILES)} (default: budget).")
    ] = None,
    max_cost: MaxCost = None,
    reference_mode: Annotated[
        ReferenceModeOption | None,
        typer.Option(
            "--reference-mode",
            help="image: send the reference photo; card: send its style card as text "
            "(default: the job's generation.reference_mode).",
        ),
    ] = None,
    yes: Yes = False,
) -> None:
    """Validate, show the cost estimate, then generate, check and inspect every row."""
    settings = get_settings()
    try:
        job = load_job(job_file)
        root = check_output_root(output or settings.shotwright_output_dir)
    except (JobConfigError, OutputPathError) as exc:
        raise fail(str(exc)) from exc
    report, csv = validate_job(job)
    if report.errors or csv is None:
        for issue in report.issues:
            typer.echo(str(issue))
        raise fail(
            "the job has errors; run `shotwright validate` for details. Nothing was billed.", 1
        )
    rows = select_rows(csv.rows, from_no=from_no, to_no=to_no)
    if not rows:
        raise fail("no rows to run (all done, or outside --from/--to)", 1)
    name = profile or settings.shotwright_profile
    cap = max_cost or job.generation.max_cost_usd
    try:
        estimate = estimate_for(
            job,
            rows=len(rows),
            references=len({r.style_key for r in rows}),
            profile=name,
            settings=settings,
            output_root=root,
        )
    except ConfigurationError as exc:
        raise fail(str(exc)) from exc
    typer.echo(f"rows:       {len(rows)} (no {rows[0].no} to {rows[-1].no}); cap ${cap:.2f}")
    for line in estimate_lines(estimate):
        typer.echo(line)
    warning = cap_warning(estimate, cap)
    if warning:
        typer.echo(warning)
    if not yes:
        typer.confirm("Start? Image generation and inspection are billed", abort=True)
    if reference_mode is not None:
        generation = job.generation.model_copy(update={"reference_mode": reference_mode.value})
        job = job.model_copy(update={"generation": generation})
    typer.echo(f"reference:  sent as {job.generation.reference_mode}")
    try:
        store = create_run(
            job, csv, rows, output_root=root, profile=name, settings=settings, max_cost_usd=cap
        )
    except (ConfigurationError, OutputPathError, RunStateError) as exc:
        raise fail(str(exc)) from exc
    typer.echo(f"run:        {store.run_dir}")
    _session(store.run_dir, None)


def resume(run_dir: RunDir, max_cost: MaxCost = None, yes: Yes = False) -> None:
    """Continue a stopped, capped or crashed run from its next unfinished row."""
    state = _store(run_dir).state
    left = state.unfinished()
    cap = max_cost or state.max_cost_usd
    typer.echo(
        f"run {state.run_id}: {len(left)} of {len(state.rows)} rows unfinished; "
        f"spent ${state.spent_usd:.4f} of ${cap:.2f}"
    )
    if not left:
        typer.echo("Nothing to resume.")
        return
    if not yes:
        typer.confirm("Resume? Image generation and inspection are billed", abort=True)
    _session(run_dir, max_cost)


def _session(run_dir: Path, max_cost: float | None) -> None:
    try:
        result = run_session(
            run_dir, settings=get_settings(), max_cost_usd=max_cost, on_line=typer.echo
        )
    except (RunLocked, ConfigurationError, RunStateError) as exc:
        raise fail(str(exc)) from exc
    state = RunStore.load(run_dir).state
    for problem in result.problems:
        typer.echo(f"note: {problem}")
    counts = ", ".join(f"{n} {k}" for k, n in sorted(state.counts().items()))
    typer.echo(
        f"{result.status}: {counts}; spent ${state.spent_usd:.4f} of ${state.max_cost_usd:.2f}"
    )
    typer.echo(f"log: {run_dir / 'run.log'}")
    if result.status != "completed":
        typer.echo(f"Continue with: shotwright resume {run_dir}")
        raise typer.Exit(code=3)


def status(run_dir: RunDir) -> None:
    """Show a run's log and progress. Makes no API calls."""
    store = _store(run_dir)
    for line in run_log_lines(store.state, store.job()):
        typer.echo(line)


def _store(run_dir: Path) -> RunStore:
    try:
        return RunStore.load(run_dir)
    except RunStateError as exc:
        raise fail(str(exc)) from exc


def parse_nos(text: str | None, allowed: list[int]) -> list[int]:
    """`all`, or a list like `1,3-5`, as row numbers (each must be in `allowed`)."""
    if not text:
        return []
    if text.strip().lower() == "all":
        return list(allowed)
    found: list[int] = []
    for part in text.split(","):
        low, _, high = part.strip().partition("-")
        try:
            first, last = int(low), int(high or low)
        except ValueError as exc:
            raise fail(f"not a row number or range: {part!r}") from exc
        found += [no for no in range(first, last + 1)]
    unknown = sorted(set(found) - set(allowed))
    if unknown:
        raise fail(f"rows not available for this action: {unknown}")
    return sorted(set(found))
