"""`shotwright review | export`: a person's decisions on a run, and writing it out."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer

from shotwright.interfaces.run_cli import ReferenceModeOption, RunDir, fail, parse_nos
from shotwright.tools import OutputPathError, RunStateError, RunStore
from shotwright.tools.export import ExportError, export_run, export_targets
from shotwright.tools.paths import expand, find_conflicts, prepare_output_root
from shotwright.tools.review import approve_override, set_reference_mode
from shotwright.tools.run_lock import RunLock, RunLocked


def _store(run_dir: Path) -> RunStore:
    try:
        return RunStore.load(run_dir)
    except RunStateError as exc:
        raise fail(str(exc)) from exc


def review(
    run_dir: RunDir,
    approve: Annotated[str | None, typer.Option(help="Rows to approve: `all` or `1,3-5`.")] = None,
    skip: Annotated[str | None, typer.Option(help="Rows to skip.")] = None,
    regenerate: Annotated[str | None, typer.Option(help="Rows to send back.")] = None,
    reference_mode: Annotated[
        ReferenceModeOption | None,
        typer.Option(
            "--reference-mode",
            help="With --regenerate: send the reference as an image or as its style card "
            "(default: the run's mode).",
        ),
    ] = None,
    reason: Annotated[
        str | None,
        typer.Option(help="Reason for skipped rows; required with --attempt (the override)."),
    ] = None,
    attempt: Annotated[
        int | None,
        typer.Option(
            min=1, help="With --approve <one row>: approve this attempt over the inspector."
        ),
    ] = None,
) -> None:
    """Approve, skip or send back rows. Only a person approves; no agent can.

    `--approve 3 --attempt 1 --reason "count off by one"` approves an attempt the inspector
    failed. Code-check failures can't be overridden.
    """
    if reference_mode is not None and not regenerate:
        raise fail("--reference-mode applies to rows sent back: add --regenerate <rows>")
    try:
        with RunLock(run_dir):
            store = _store(run_dir)
            state = store.state
            if attempt is not None:
                _override(store, approve, attempt, reason)
                return
            waiting = [r.no for r in state.rows if r.status == "needs_review"]
            finished = [r.no for r in state.rows if r.finished]
            actions = [
                (parse_nos(approve, waiting), "approved", None),
                (
                    parse_nos(skip, [r.no for r in state.rows if r.status != "skipped"]),
                    "skipped",
                    reason or "skipped in review",
                ),
                (parse_nos(regenerate, finished), "pending", None),
            ]
            for nos, status_, why in actions:
                for no in nos:
                    store.set_row_status(no, status_, reason=why)
                    if status_ == "pending":
                        mode = set_reference_mode(store, no, reference_mode)
                        typer.echo(f"{no} — {status_} (reference as {mode})")
                    else:
                        typer.echo(f"{no} — {status_}")
            for row in store.state.rows:
                if row.status == "needs_review" and row.chosen:
                    typer.echo(f"needs review: {row.no} — {row.target} ({row.chosen.image_file})")
    except RunLocked as exc:
        raise fail(str(exc)) from exc
    except RunStateError as exc:
        raise fail(str(exc), 1) from exc


def _override(store: RunStore, approve: str | None, attempt: int, reason: str | None) -> None:
    rows = parse_nos(approve, [r.no for r in store.state.rows]) if approve else []
    if len(rows) != 1:
        raise fail("--attempt needs --approve with exactly one row")
    if not reason or not reason.strip():
        raise fail("--attempt needs --reason: it is saved in the manifest")
    row = approve_override(store, rows[0], attempt, reason)
    findings = ", ".join(row.attempts[attempt - 1].override.findings)  # type: ignore[union-attr]
    typer.echo(f"{row.no} — approved attempt {attempt} over the inspector ({findings}): {reason}")


def _ask_policy() -> str:
    while True:
        answer = typer.prompt("skip, overwrite or keep-both?").strip().lower()
        if answer in ("skip", "overwrite", "keep-both"):
            return answer.replace("-", "_")
        typer.echo("Please answer skip, overwrite or keep-both.")


def export(
    run_dir: RunDir,
    to: Annotated[Path | None, typer.Option(help="Folder to export to (default: the run).")] = None,
    on_conflict: Annotated[str, typer.Option(help="ask | skip | overwrite | keep-both")] = "ask",
    zip_: Annotated[bool, typer.Option("--zip/--no-zip", help="Also build a zip.")] = True,
    update_source: Annotated[
        bool, typer.Option(help="Also write `done` into the source CSV.")
    ] = False,
) -> None:
    """Write approved images, the manifest, the CSV with `done` filled in, and a zip."""
    if on_conflict not in ("ask", "skip", "overwrite", "keep-both"):
        raise fail("--on-conflict must be ask, skip, overwrite or keep-both")
    try:
        with RunLock(run_dir):
            store = _store(run_dir)
            state, job = store.state, store.job()
            root = prepare_output_root(expand(to)) if to else run_dir
            policy = on_conflict.replace("-", "_")
            existing = find_conflicts(root, export_targets(state))
            if existing and policy == "ask":
                typer.echo(f"{len(existing)} file(s) already exist, e.g. {existing[0]}")
                policy = _ask_policy()
            result = export_run(
                run_dir,
                state,
                job,
                target=root,
                policy=policy,  # type: ignore[arg-type]
                make_zip=zip_,
                update_source=update_source,
            )
    except RunLocked as exc:
        raise fail(str(exc)) from exc
    except (ExportError, OutputPathError) as exc:
        raise fail(str(exc), 1) from exc
    typer.echo(f"exported {len(result.written)} image(s) to {result.target}")
    if result.skipped:
        typer.echo(f"skipped {len(result.skipped)} existing file(s)")
    typer.echo(f"manifest: {result.manifest}")
    typer.echo(f"csv:      {result.done_csv}")
    if result.zip_file:
        typer.echo(f"zip:      {result.zip_file}")
    if result.source_updated:
        typer.echo(f"updated:  {state.source_csv}")
