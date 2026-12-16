"""A person's override: approve an attempt the inspector failed, with a reason.

Only a person approves, and only an inspector's findings can be overridden. An attempt that
failed any code check (size, background, margin, fill, strong text, exposure) can't be: code
always wins. The reason is saved on the attempt and appears in the manifest.
"""

from __future__ import annotations

from shotwright.schemas import Override, RowState, RunState
from shotwright.tools.run_store import RunStateError, RunStore

OVERRIDABLE_STATUSES = frozenset({"needs_review", "skipped", "approved"})


def overridable_findings(row: RowState, index: int) -> list[str]:
    """The inspector findings a person may override on attempt `index` of `row`.

    Raises:
        RunStateError: If the attempt can't be overridden, saying why.
    """
    if not 1 <= index <= len(row.attempts):
        raise RunStateError(f"Row {row.no} has no attempt {index}")
    attempt = row.attempts[index - 1]
    if row.status not in OVERRIDABLE_STATUSES:
        raise RunStateError(f"Row {row.no} is {row.status}; finish or stop the run first")
    if attempt.image_file is None or attempt.error or attempt.passed is None:
        raise RunStateError(f"Row {row.no} attempt {index} has no judged image")
    if attempt.passed:
        raise RunStateError(f"Row {row.no} attempt {index} passed; approve it without --attempt")
    failed = [c for c in attempt.checks if not c.passed]
    code = [c.name for c in failed if c.source == "code"]
    if code:
        raise RunStateError(
            f"Row {row.no} attempt {index} failed code checks ({', '.join(code)}); "
            "only inspector findings can be overridden"
        )
    if not failed:
        raise RunStateError(f"Row {row.no} attempt {index} has no failed finding to override")
    return [c.name for c in failed]


def approve_override(store: RunStore, no: int, index: int, reason: str) -> RowState:
    """Approve attempt `index` of row `no` over the inspector's findings, with `reason`."""
    reason = reason.strip()
    if not reason:
        raise RunStateError("An override needs a reason")
    findings = overridable_findings(store.state.row(no), index)

    def change(state: RunState) -> None:
        row = state.row(no)
        row.attempts[index - 1].override = Override(reason=reason, findings=findings)
        row.chosen_index, row.status, row.skip_reason = index, "approved", None

    store.edit(change)
    return store.state.row(no)


def set_reference_mode(store: RunStore, no: int, mode: object | None) -> str:
    """Set how a row sent back sends its reference (`image` or `card`); None returns it to
    the run's mode. Returns the mode its next attempts will use."""
    value = getattr(mode, "value", mode)
    if value not in (None, "image", "card"):
        raise RunStateError(f"Unknown reference mode {value!r}")

    def change(state: RunState) -> None:
        state.row(no).reference_mode = value  # type: ignore[assignment]

    store.edit(change)
    return value or store.job().generation.reference_mode
