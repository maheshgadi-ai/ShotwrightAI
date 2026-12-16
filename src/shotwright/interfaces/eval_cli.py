"""`shotwright eval ...`: evaluation commands. `defects`, `checks`, `batch` and `plan` are
free; `inspector` and `reference` are billed and ask first (see `eval_billed_cli`)."""

from __future__ import annotations

from collections import Counter
from datetime import date
from pathlib import Path
from typing import Annotated

import typer

from shotwright.evals import DEFECTS, build_defect_set, sources_from_dir, synthetic_sources
from shotwright.evals.batch_metrics import batch_metrics
from shotwright.evals.checker_accuracy import run_code_checks
from shotwright.evals.report import batch_lines, code_section, set_header, write_report
from shotwright.evals.sources import SetSource, sources_from_run, write_set_source
from shotwright.interfaces import eval_billed_cli as billed
from shotwright.interfaces.run_cli import fail, parse_nos
from shotwright.tools.run_store import RunStateError, RunStore

eval_app = typer.Typer(
    help="Evaluations. defects, checks, batch and plan are free; inspector and reference "
    "are billed and show their cost first.",
    no_args_is_help=True,
)
ResultsDir = Annotated[Path, typer.Option(help="Where reports are written.", file_okay=False)]
DEFAULT_RESULTS = Path("evals/results")


@eval_app.command("defects")
def defects(
    out: Annotated[Path, typer.Argument(help="Folder to write images/ and labels.csv into.")],
    source: Annotated[
        Path | None, typer.Option(help="Folder of good images (one generic prompt).")
    ] = None,
    run: Annotated[
        Path | None,
        typer.Option(help="A finished run: its approved images, prompts and references."),
    ] = None,
    rows: Annotated[
        str | None, typer.Option(help="With --run: rows to use, e.g. 1,4,7,10.")
    ] = None,
    count: Annotated[int, typer.Option(min=1, help="Synthetic good images to make.")] = 6,
    seed: Annotated[int, typer.Option(help="Seed for synthetic images and defects.")] = 0,
) -> None:
    """Build the labelled planted-defect set for checker accuracy. Free and deterministic."""
    if out.exists() and any(out.iterdir()):
        raise fail(f"{out} is not empty")
    if source and run:
        raise fail("use --source or --run, not both")
    if run is not None:
        try:
            store = RunStore.load(run)
        except RunStateError as exc:
            raise fail(str(exc)) from exc
        nos = parse_nos(rows, [r.no for r in store.state.rows]) if rows else None
        sources = sources_from_run(run, nos)
    elif source is not None:
        sources = sources_from_dir(source)
    else:
        sources = synthetic_sources(count, seed=seed)
    if not sources:
        raise fail("no good images found")
    labels = build_defect_set(sources, out, seed=seed)
    if run is not None:
        write_set_source(run, out)
    per_defect = Counter(label.defect for label in labels)
    typer.echo(f"{len(labels)} images from {len(sources)} sources in {out}")
    typer.echo(f"  good: {per_defect['good']}")
    for name, spec in DEFECTS.items():
        typer.echo(f"  {name:<17} {per_defect[name]:>3}  {spec.description}")


@eval_app.command("checks")
def checks(
    set_dir: Annotated[Path, typer.Argument(help="A set made by `shotwright eval defects`.")],
    results_dir: ResultsDir = DEFAULT_RESULTS,
    name: Annotated[str | None, typer.Option(help="Report name (default: the set's).")] = None,
) -> None:
    """The code checks over a labelled set: precision and recall per check and per defect.
    Free (offline OCR)."""
    if not (set_dir / "labels.csv").is_file():
        raise fail(f"{set_dir} has no labels.csv")
    done = 0

    def tick(_label, _outcome) -> None:
        nonlocal done
        done += 1
        if done % 16 == 0:
            typer.echo(f"  {done} images checked")

    labels, outcomes = run_code_checks(set_dir, on_image=tick)
    title = name or f"checker-accuracy-{set_dir.name}"
    section = code_section(labels, outcomes)
    source = SetSource.load(set_dir)
    header = set_header(set_dir, labels, source.run_id if source else None)
    lines = [f"# Checker accuracy: code checks ({set_dir.name})", "", *header, *section]
    data = {"set": set_dir.name, "images": len(labels)}
    path = write_report(results_dir, title, lines, data)
    typer.echo("\n".join(section))
    typer.echo(f"report: {path}")


@eval_app.command("batch")
def batch(
    runs: Annotated[list[Path], typer.Argument(help="Finished run folders.")],
    results_dir: ResultsDir = DEFAULT_RESULTS,
    name: Annotated[str, typer.Option(help="Report name.")] = "batch",
) -> None:
    """First-try pass rate, regenerations, skips, cost and time per approved image, and
    human rejections, from runs' saved state. Free."""
    metrics = []
    for run_dir in runs:
        try:
            store = RunStore.load(run_dir)
        except RunStateError as exc:
            raise fail(str(exc)) from exc
        metrics.append(batch_metrics(store.state, store.job().generation.max_regenerations))
    lines = batch_lines(metrics)
    data = {m.run_id: {k: v for k, v in vars(m).items() if k != "modes"} for m in metrics}
    header = [
        "# Batch metrics",
        "",
        f"From the saved state of {len(metrics)} run(s); no model was called. "
        f'Date {date.today().isoformat()}. Definitions: docs/evaluation.md, "Batch run".',
        "",
    ]
    path = write_report(results_dir, name, [*header, *lines], data)
    typer.echo("\n".join(lines))
    typer.echo(f"report: {path}")


eval_app.command("plan")(billed.plan)
eval_app.command("inspector")(billed.inspector)
eval_app.command("reference")(billed.reference)
eval_app.command("reference-report")(billed.reference_report)
