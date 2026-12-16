"""The billed evaluations: each shows its cost estimate and asks before any call.

`plan` prints every billed evaluation's estimate for both profiles and bills nothing.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Annotated

import typer
from agentkit.config import ConfigurationError

from shotwright.config import Settings, get_settings
from shotwright.evals.checker_accuracy import load_code_results
from shotwright.evals.defect_set import read_labels
from shotwright.evals.estimates import (
    EvalEstimate,
    Prices,
    estimate_lines,
    inspector_estimate,
    judge_calls,
    prices,
    reference_estimate,
)
from shotwright.evals.inspector_eval import (
    EvalSetError,
    inspect_set,
    latest,
    pending,
    require_source,
)
from shotwright.evals.judging import judge_journal, run_judging, summarize
from shotwright.evals.models import build_eval_models
from shotwright.evals.reference_eval import latest_arms, pending_arms, plan_arms, run_arms
from shotwright.evals.reference_report import reference_report as build_reference_report
from shotwright.evals.reference_report import write_leak_template
from shotwright.evals.report import code_section, inspector_section, set_header, write_report
from shotwright.interfaces.estimate_text import estimate_for
from shotwright.interfaces.estimate_text import estimate_lines as run_lines
from shotwright.interfaces.run_cli import fail, parse_nos
from shotwright.schemas.evals import ARMS, Arm
from shotwright.tools import load_job
from shotwright.tools.validation import validate_job

Yes = Annotated[bool, typer.Option("--yes", "-y", help="Start without asking.")]
MaxCost = Annotated[float | None, typer.Option(min=0.01, help="Cost cap (default: recommended).")]
Profile = Annotated[str, typer.Option(help="Routing profile: budget or default.")]
Concurrency = Annotated[int, typer.Option(min=1, max=8, help="Calls at a time.")]
ResultsDir = Annotated[Path, typer.Option(help="Where reports are written.", file_okay=False)]
RunsRoot = Annotated[
    Path, typer.Option(help="Earlier runs, for measured unit costs.", file_okay=False)
]
EXAMPLE_JOB = Path("examples/grocery-sample/job.yaml")
META_FILE = "eval.json"


def _prices(profile: str, settings: Settings, runs_root: Path, job_file: Path) -> Prices:
    job = load_job(job_file)

    def unit(name: str):
        return estimate_for(
            job, rows=1, references=1, profile=name, settings=settings, output_root=runs_root
        )

    return prices(profile, settings, unit)


def _confirm(estimate: EvalEstimate, max_cost: float | None, yes: bool) -> float:
    for line in estimate_lines(estimate):
        typer.echo(line)
    cap = max_cost or estimate.recommended_cap
    if cap < estimate.total:
        typer.echo(f"warning: the cap ${cap:.2f} is below the estimate; it stops early")
    if not yes:
        typer.confirm(f"Start? This is billed (cap ${cap:.2f})", abort=True)
    return cap


def _read_meta(path: Path) -> dict:
    """A saved `eval.json`. The job is recorded by file name, since reports are shared;
    older files hold its absolute path."""
    meta = json.loads(path.read_text(encoding="utf-8"))
    return {**meta, "job": Path(meta["job"]).name}


def _arms(text: str) -> list[Arm]:
    arms = [a.strip() for a in text.split(",") if a.strip()]
    unknown = [a for a in arms if a not in ARMS]
    if unknown or len(arms) < 2:
        raise fail(f"--arms needs two or more of {', '.join(ARMS)}")
    return list(dict.fromkeys(arms))  # type: ignore[arg-type]


def plan(
    job_file: Annotated[Path, typer.Option("--job", help="Job for the reference comparison.")] = (
        EXAMPLE_JOB
    ),
    images: Annotated[int, typer.Option(help="Images in the inspector's set.")] = 64,
    runs_root: RunsRoot = Path("outputs"),
) -> None:
    """Every billed evaluation's cost estimate, for both profiles. Bills nothing."""
    settings = get_settings()
    job = load_job(job_file)
    _report, csv = validate_job(job)
    if csv is None:
        raise fail(f"{job_file} does not validate")
    by_folder = dict(Counter(row.folder for row in csv.rows))
    for profile in ("budget", "default"):
        try:
            p = _prices(profile, settings, runs_root, job_file)
            run = estimate_for(
                job,
                rows=len(csv.rows),
                references=len(by_folder),
                profile=profile,
                settings=settings,
                output_root=runs_root,
            )
        except ConfigurationError as exc:
            raise fail(str(exc)) from exc
        typer.echo(f"== {profile} ==")
        estimates = [
            inspector_estimate({1024: images, 768: images}, len(by_folder), profile, p),
            reference_estimate(
                {arm: len(csv.rows) for arm in ARMS},
                judge_calls(by_folder, list(ARMS), 1),
                len(by_folder),
                profile,
                p,
            ),
        ]
        for estimate in estimates:
            typer.echo("\n".join(estimate_lines(estimate)))
        typer.echo(f"Batch run of {job.name} ({len(csv.rows)} rows):")
        typer.echo("\n".join("  " + line for line in run_lines(run)))
    typer.echo("Nothing was billed.")


def inspector(
    set_dir: Annotated[Path, typer.Argument(help="A set built with `eval defects --run`.")],
    profile: Profile = "budget",
    sizes: Annotated[str, typer.Option(help="Image sizes to inspect at.")] = "1024,768",
    concurrency: Concurrency = 3,
    max_cost: MaxCost = None,
    yes: Yes = False,
    results_dir: ResultsDir = Path("evals/results"),
    runs_root: RunsRoot = Path("outputs"),
    job_file: Annotated[Path, typer.Option("--job", help="Job used for unit costs.")] = EXAMPLE_JOB,
) -> None:
    """The inspector over a labelled set at each size (billed), then the report."""
    try:
        side = [int(s) for s in sizes.split(",")]
        source, _ = require_source(set_dir)
    except (ValueError, EvalSetError) as exc:
        raise fail(str(exc)) from exc
    todo = pending(set_dir, profile, side)
    settings = get_settings()
    if todo:
        counts = Counter(size for _, size in todo)
        p = _prices(profile, settings, runs_root, job_file)
        folders = len({label.folder for label, _ in todo})
        cap = _confirm(inspector_estimate(dict(counts), folders, profile, p), max_cost, yes)
        models = build_eval_models(settings, profile, cap)
        result = inspect_set(
            set_dir,
            models=models,
            profile=profile,
            sizes=side,
            concurrency=concurrency,
            cache_dir=set_dir / ".style-cards",
            on_line=typer.echo,
        )
        typer.echo(f"inspected {result.done}; spent ${models.usage.cost_usd:.4f}")
        if result.stopped:
            typer.echo(f"note: {result.stopped}; run again to continue")
    labels = read_labels(set_dir)
    outcomes = load_code_results(set_dir) or {}
    section, summary = inspector_section(labels, latest(set_dir, profile), side)
    lines = [f"# Checker accuracy ({set_dir.name}, profile {profile})", ""]
    lines += set_header(set_dir, labels, source.run_id)
    lines += [
        "## Code checks",
        "",
        *code_section(labels, outcomes),
        "",
        "## Inspector",
        "",
        *section,
    ]
    path = write_report(results_dir, f"checker-accuracy-{set_dir.name}-{profile}", lines, summary)
    typer.echo(f"report: {path}")


def reference(
    job_file: Annotated[Path, typer.Argument(help="job.yaml whose rows to compare.")],
    out: Annotated[Path, typer.Option(help="Scratch folder for the images and journals.")],
    rows: Annotated[str | None, typer.Option(help="Rows to use (default: all).")] = None,
    arms: Annotated[str, typer.Option(help="Arms to compare.")] = "image,card,none",
    repeats: Annotated[int, typer.Option(min=1, max=5)] = 1,
    profile: Profile = "budget",
    concurrency: Concurrency = 3,
    max_cost: MaxCost = None,
    yes: Yes = False,
    results_dir: ResultsDir = Path("evals/results"),
    runs_root: RunsRoot = Path("outputs"),
) -> None:
    """Make each row in each arm, check, inspect and judge them (billed), then report."""
    chosen = _arms(arms)
    job = load_job(job_file)
    report, csv = validate_job(job)
    if csv is None or not report.ok:
        raise fail(f"{job_file} does not validate; run `shotwright validate` for details")
    nos = parse_nos(rows, [r.no for r in csv.rows]) if rows else [r.no for r in csv.rows]
    selected = [r for r in csv.rows if r.no in nos]
    if own := [r.no for r in selected if r.reference]:
        raise fail(f"the reference comparison uses one reference per folder; leave out rows {own}")
    meta = {
        "job": job_file.name,
        "job_name": job.name,
        "rows": nos,
        "arms": chosen,
        "repeats": repeats,
        "profile": profile,
    }
    meta_path = out / META_FILE
    if meta_path.is_file() and _read_meta(meta_path) != meta:
        raise fail(f"{out} holds an evaluation with other settings; use a new --out")
    settings = get_settings()
    todo = pending_arms(out, plan_arms(selected, chosen, repeats))
    by_folder = dict(Counter(r.folder for r in selected))
    judged = len([r for r in judge_journal(out).load() if r.choice is not None])
    calls = judge_calls(by_folder, chosen, repeats)
    remaining = sum(calls.values()) - judged
    if todo or remaining > 0:
        per_arm = {arm: sum(i.arm == arm for i in todo) for arm in chosen}
        left = {k: round(v * remaining / max(1, sum(calls.values()))) for k, v in calls.items()}
        p = _prices(profile, settings, runs_root, job_file)
        estimate = reference_estimate(per_arm, left, len(by_folder), profile, p)
        cap = _confirm(estimate, max_cost, yes)
        out.mkdir(parents=True, exist_ok=True)
        meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
        models = build_eval_models(settings, profile, cap)
        made = run_arms(
            out,
            job,
            selected,
            models=models,
            arms=chosen,
            repeats=repeats,
            concurrency=concurrency,
            on_line=typer.echo,
        )
        if made.stopped:
            typer.echo(f"note: {made.stopped}; run again to continue")
            raise typer.Exit(code=1)
        judging = run_judging(
            out,
            job,
            latest_arms(out),
            models=models,
            arms=chosen,
            repeats=repeats,
            concurrency=concurrency,
            on_line=typer.echo,
        )
        typer.echo(f"spent ${models.usage.cost_usd:.4f}")
        if judging.stopped:
            typer.echo(f"note: {judging.stopped}; run again to continue")
    reference_report_cmd(out, results_dir)


def reference_report_cmd(out: Path, results_dir: Path) -> None:
    meta = _read_meta(out / META_FILE)
    records = list(latest_arms(out).values())
    write_leak_template(out, records)
    judged = summarize(judge_journal(out).load())
    lines, data = build_reference_report(out, records, judged, meta["arms"], meta)
    name = f"reference-{meta['job_name']}-{meta['profile']}"
    path = write_report(results_dir, name, lines, data)
    typer.echo("\n".join(lines))
    typer.echo(f"leak labels: {out / 'leak-labels.csv'}")
    typer.echo(f"report: {path}")


def reference_report(
    out: Annotated[Path, typer.Argument(help="The folder `eval reference` wrote to.")],
    results_dir: ResultsDir = Path("evals/results"),
) -> None:
    """Rebuild the reference comparison's report (after filling in leak labels). Free."""
    if not (out / META_FILE).is_file():
        raise fail(f"{out} holds no reference comparison")
    reference_report_cmd(out, results_dir)
