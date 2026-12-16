"""`shotwright reframe`: recover skipped rows from the images they already paid for."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer
from agentkit.config import ConfigurationError

from shotwright.config import get_settings
from shotwright.interfaces.run_cli import parse_nos
from shotwright.orchestrator.normalize import NormalizeCandidate, normalize_run
from shotwright.orchestrator.recover import RecoveryPlan, mean_inspection_cost, recover_run
from shotwright.tools.run_lock import RunLocked
from shotwright.tools.run_store import RunStateError, RunStore


def plan_lines(plan: RecoveryPlan) -> list[str]:
    """Each skipped row's saved attempts after reframing, and what inspecting them costs."""
    lines = []
    for no, candidates in plan.rows.items():
        lines.append(f"{no} — {'recoverable' if plan.ready(no) else 'not recoverable'}")
        for c in candidates:
            if c.ready:
                state = "ready for the inspector"
            elif not c.plan.ok:
                state = f"not reframed: {c.plan.reason}"
            else:
                state = f"still fails: {', '.join(c.failures)}"
            scale = f"scale {c.plan.scale:.2f}, " if c.plan.ok else ""
            lines.append(f"    attempt {c.index}: {scale}{state}")
    low, high = plan.cost_range
    lines.append(
        f"{len(plan.recoverable)} of {len(plan.rows)} skipped row(s) have an attempt that "
        f"passes every code check after reframing."
    )
    lines.append(
        f"cost: inspections only, ${plan.per_inspection:.4f} each: ${low:.4f} if each row's "
        f"first try passes, at most ${high:.4f}. No images are generated."
    )
    return lines


def reframe(
    run_dir: Annotated[Path, typer.Argument(help="The run folder.")],
    rows: Annotated[str | None, typer.Option(help="Skipped rows only: `all` or `2,3-5`.")] = None,
    dry_run: Annotated[
        bool, typer.Option("--dry-run", help="Reframe and check only; inspect nothing.")
    ] = False,
    yes: Annotated[bool, typer.Option("--yes", "-y", help="Inspect without asking.")] = False,
    normalize: Annotated[
        bool,
        typer.Option(
            "--normalize",
            help="Instead: shrink passing images above the target size to it (rows awaiting "
            "review only), and inspect the shrunk copies.",
        ),
    ] = False,
) -> None:
    """Reframe the saved images of skipped rows and inspect those that pass the code checks.

    Free until the inspections, which are billed; no image is generated. It also records
    which failed attempts could be reframed, for later cost estimates.
    """
    if normalize:
        _normalize(run_dir, dry_run=dry_run, yes=yes)
        return
    try:
        skipped = [r.no for r in RunStore.load(run_dir).state.rows if r.status == "skipped"]
    except RunStateError as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=2) from exc
    if not skipped:
        typer.echo("No skipped rows.")
        return
    nos = set(parse_nos(rows, skipped)) if rows else None

    def confirm(plan: RecoveryPlan) -> bool:
        for line in plan_lines(plan):
            typer.echo(line)
        if dry_run:
            typer.echo("Dry run: nothing was inspected or billed.")
            return False
        return yes or typer.confirm("Inspect? Inspections are billed")

    try:
        result = recover_run(
            run_dir, settings=get_settings(), nos=nos, confirm=confirm, on_line=typer.echo
        )
    except (RunLocked, ConfigurationError, RunStateError) as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=2) from exc
    if not result.plan.recoverable:
        typer.echo("Nothing to inspect.")
    for problem in result.problems:
        typer.echo(f"note: {problem}")
    if result.inspected:
        state = RunStore.load(run_dir).state
        typer.echo(
            f"recovered {len(result.recovered)} of {len(result.plan.recoverable)} row(s); "
            f"spent ${state.spent_usd:.4f} of ${state.max_cost_usd:.2f}"
        )
        if result.recovered:
            typer.echo(f"Review them with: shotwright review {run_dir}")


def normalize_lines(candidates: list[NormalizeCandidate], per_inspection: float) -> list[str]:
    lines = []
    for c in candidates:
        if c.ready:
            state = "ready for the inspector"
        elif not c.plan.ok:
            state = f"not normalized: {c.plan.reason}"
        else:
            state = f"shrunk copy fails: {', '.join(c.failures)}"
        fills = (
            f"fill {c.plan.fill_before:.0%} -> {c.plan.fill_after:.0%}, scale {c.plan.scale:.2f}"
        )
        lines.append(f"{c.no} — attempt {c.index}: {fills}; {state}")
    ready = sum(c.ready for c in candidates)
    lines.append(
        f"{ready} image(s) above the target band can be normalized; inspections only, "
        f"${per_inspection:.4f} each: ${ready * per_inspection:.4f}. No images are generated."
    )
    return lines


def _normalize(run_dir: Path, *, dry_run: bool, yes: bool) -> None:
    try:
        per_inspection = mean_inspection_cost(RunStore.load(run_dir))
    except RunStateError as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=2) from exc

    def confirm(candidates: list[NormalizeCandidate]) -> bool:
        for line in normalize_lines(candidates, per_inspection):
            typer.echo(line)
        if dry_run:
            typer.echo("Dry run: nothing was inspected or billed.")
            return False
        return yes or typer.confirm("Inspect the shrunk copies? Inspections are billed")

    try:
        result = normalize_run(
            run_dir, settings=get_settings(), confirm=confirm, on_line=typer.echo
        )
    except (RunLocked, ConfigurationError, RunStateError) as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=2) from exc
    if not result.candidates:
        typer.echo("Every image awaiting review is within the target band.")
    for problem in result.problems:
        typer.echo(f"note: {problem}")
    if result.inspected:
        typer.echo(f"normalized {len(result.normalized)} image(s)")
