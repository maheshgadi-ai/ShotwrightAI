"""The run log: what the run sends besides each prompt, then one line per finished row.

Rewritten from the run state, so it is always complete and in row order:

    <no> — <folder>/<file_name>
    <no> — SKIPPED (<reason>)
"""

from __future__ import annotations

from pathlib import Path

from shotwright.schemas import JobConfig, RunState
from shotwright.tools.paths import atomic_write

LOG_FILE = "run.log"


def run_log_lines(state: RunState, job: JobConfig) -> list[str]:
    lines = [
        f"run {state.run_id} · job {state.job_name} · profile {state.profile} · "
        f"status {state.status}",
        f"generator {state.generator_model or '?'} · inspector {state.inspector_model or '?'}",
        "added to every prompt (the prompt itself is sent word for word):",
        *(
            f"  reference for {folder}: {path.name}"
            for folder, path in sorted(job.references.items())
        ),
        *(f"  reference for row {row.no}: {row.reference}" for row in state.rows if row.reference),
        f"  style instruction: {job.style_instruction}",
        "",
    ]
    lines += [row.log_line for row in state.rows if row.finished]
    counts = state.counts()
    summary = ", ".join(f"{counts[k]} {k}" for k in sorted(counts))
    lines += ["", f"{summary}; spent ${state.spent_usd:.4f} of ${state.max_cost_usd:.2f}"]
    return lines


def write_run_log(run_dir: Path, state: RunState, job: JobConfig) -> Path:
    text = "\n".join(run_log_lines(state, job)) + "\n"
    return atomic_write(run_dir / LOG_FILE, text.encode("utf-8"), root=run_dir)
