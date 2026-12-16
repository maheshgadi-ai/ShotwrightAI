"""The `shotwright` command line."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer
from agentkit.config import ConfigurationError

from shotwright import __version__
from shotwright.config import CHAT_ROLES, GENERATOR_ROLE, PROFILES, get_settings, resolve_roles
from shotwright.interfaces import reframe_cli, review_cli, run_cli
from shotwright.interfaces.estimate_text import cap_warning, estimate_for, estimate_lines
from shotwright.interfaces.eval_cli import eval_app
from shotwright.schemas import CheckSettings, JobConfig, ValidationReport
from shotwright.tools import (
    JobConfigError,
    OutputPathError,
    check_output_root,
    load_job,
    validate_job,
)
from shotwright.tools.checks import passed, run_checks

app = typer.Typer(
    name="shotwright",
    help="Turn a spreadsheet of prompts into a consistent, checked product-photo catalog.",
    no_args_is_help=True,
    add_completion=False,
)
app.add_typer(eval_app, name="eval")


def _version(value: bool) -> None:
    if value:
        typer.echo(f"shotwright {__version__}")
        raise typer.Exit()


@app.callback()
def main(
    version: Annotated[
        bool,
        typer.Option("--version", callback=_version, is_eager=True, help="Show the version."),
    ] = False,
) -> None:
    """ShotwrightAI command line."""


@app.command()
def models(
    profile: Annotated[
        str | None,
        typer.Option(help=f"Routing profile: {' | '.join(PROFILES)} (default: budget)."),
    ] = None,
) -> None:
    """Show which model serves each role, after environment overrides. Makes no API calls."""
    settings = get_settings()
    name = profile or settings.shotwright_profile
    try:
        chat, generator = resolve_roles(name, settings)
    except ConfigurationError as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=2) from exc
    typer.echo(f"profile: {name}")
    for role in (CHAT_ROLES[0], GENERATOR_ROLE, *CHAT_ROLES[1:]):
        if role == GENERATOR_ROLE:
            detail = f"{generator.label} (quality {generator.quality})"
        else:
            spec = chat[role]
            effort = f" (effort {spec.reasoning_effort})" if spec.reasoning_effort else ""
            detail = f"{spec.label}{effort}"
        typer.echo(f"  {role:<14} {detail}")


@app.command()
def validate(
    job_file: Annotated[Path, typer.Argument(help="Path to job.yaml.")],
    output: Annotated[
        Path | None,
        typer.Option("--output", help="Output folder to check (default: SHOTWRIGHT_OUTPUT_DIR)."),
    ] = None,
    profile: Annotated[
        str | None,
        typer.Option(help=f"Profile to estimate: {' | '.join(PROFILES)} (default: budget)."),
    ] = None,
    max_cost: Annotated[
        float | None,
        typer.Option("--max-cost", help="Cost cap to check (default: the job's).", min=0.01),
    ] = None,
) -> None:
    """Check the CSV, references and output folder, and estimate the cost. Bills nothing."""
    try:
        job = load_job(job_file)
    except JobConfigError as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=2) from exc
    report, _ = validate_job(job)
    typer.echo(f"job:        {job.name}")
    typer.echo(f"csv:        {job.csv}")
    folders = ", ".join(f"{k} {v}" for k, v in sorted(report.rows_per_folder.items()))
    typer.echo(
        f"rows:       {report.row_count} ({report.done_count} already done)"
        + (f"; {folders}" if folders else "")
    )
    for folder, path in sorted(job.references.items()):
        typer.echo(f"reference:  {folder} -> {path}")
    typer.echo(
        f"image:      {job.image.size}, output {job.output.format}, "
        f"cap ${job.generation.max_cost_usd:.2f}"
    )
    errors = len(report.errors)
    root: Path | None = None
    try:
        root = check_output_root(output or get_settings().shotwright_output_dir)
        typer.echo(f"output:     {root} (writable)")
    except OutputPathError as exc:
        typer.echo(f"ERROR [output] {exc}")
        errors += 1
    for issue in report.issues:
        typer.echo(str(issue))
    warnings = len(report.warnings)
    if report.row_count:
        cost_errors, cost_warnings = _show_estimate(job, report, profile, max_cost, root)
        errors, warnings = errors + cost_errors, warnings + cost_warnings
    if errors:
        typer.echo(f"{errors} error(s), {warnings} warning(s). Nothing was billed.")
        raise typer.Exit(code=1)
    typer.echo(f"Valid, with {warnings} warning(s). Nothing was billed.")


def _show_estimate(
    job: JobConfig,
    report: ValidationReport,
    profile: str | None,
    max_cost: float | None,
    output_root: Path | None,
) -> tuple[int, int]:
    """Print the cost estimate and any cap warning; return (errors, warnings)."""
    settings = get_settings()
    try:
        estimate = estimate_for(
            job,
            rows=report.row_count - report.done_count,
            references=report.reference_count,
            profile=profile or settings.shotwright_profile,
            settings=settings,
            output_root=output_root,
        )
    except ConfigurationError as exc:
        typer.echo(f"ERROR [cost] {exc}")
        return 1, 0
    for line in estimate_lines(estimate):
        typer.echo(line)
    warning = cap_warning(estimate, max_cost or job.generation.max_cost_usd)
    if warning:
        typer.echo(warning)
    return 0, int(warning is not None)


@app.command()
def check(
    image: Annotated[Path, typer.Argument(help="Image file to check.")],
    prompt: Annotated[str, typer.Option(help="The prompt the image answers.")] = "",
    job_file: Annotated[
        Path | None, typer.Option("--job", help="job.yaml for size and thresholds.")
    ] = None,
    size: Annotated[int | None, typer.Option(help="Expected size (default 1024).")] = None,
) -> None:
    """Run the deterministic checks on one image. No model is called."""
    settings, expected = CheckSettings(), 1024
    if job_file:
        try:
            job = load_job(job_file)
        except JobConfigError as exc:
            typer.echo(f"Error: {exc}", err=True)
            raise typer.Exit(code=2) from exc
        settings, expected = job.checks, job.image.pixels
    try:
        data = image.read_bytes()
    except OSError as exc:
        typer.echo(f"Error: cannot read {image}: {exc}", err=True)
        raise typer.Exit(code=2) from exc
    results = run_checks(data, prompt=prompt, size=size or expected, settings=settings)
    for result in results:
        mark = "n/a " if not result.applicable else ("pass" if result.passed else "FAIL")
        typer.echo(f"{mark}  {result.name:<10} {result.detail}")
    if not passed(results):
        raise typer.Exit(code=1)


app.command("run")(run_cli.run)
app.command("resume")(run_cli.resume)
app.command("status")(run_cli.status)
app.command("review")(review_cli.review)
app.command("export")(review_cli.export)
app.command("reframe")(reframe_cli.reframe)
