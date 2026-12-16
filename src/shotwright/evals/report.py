"""Markdown reports for the checker-accuracy and batch evaluations (`evals/results/`)."""

from __future__ import annotations

import json
from collections.abc import Iterable
from datetime import date
from pathlib import Path

from shotwright.evals.batch_metrics import BatchMetrics
from shotwright.evals.defect_set import LabeledImage
from shotwright.evals.scoring import (
    DefectRow,
    Score,
    check_scores,
    code_defect_rows,
    defect_rows,
    text_catches,
)
from shotwright.schemas.evals import CodeOutcome, InspectorRecord


def pct(value: float | None) -> str:
    return "—" if value is None else f"{value:.0%}"


def table(header: list[str], rows: Iterable[list[str]]) -> list[str]:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    return lines + ["| " + " | ".join(row) + " |" for row in rows]


def write_report(results_dir: Path, name: str, lines: list[str], data: dict) -> Path:
    """`<date>-<name>.md` and `.json` in `results_dir`; returns the Markdown path."""
    results_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{date.today().isoformat()}-{name}"
    (results_dir / f"{stem}.json").write_text(json.dumps(data, indent=2, default=str) + "\n")
    path = results_dir / f"{stem}.md"
    path.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")
    return path


def _defect_table(rows: list[DefectRow], with_detail: bool) -> list[str]:
    header = ["Defect", "Images", "Caught", "Recall", "Precision vs untouched", "Expected"]
    header += ["Detail"] if with_detail else []
    body = []
    for r in rows:
        line = [
            f"`{r.defect}`",
            str(r.images),
            str(r.caught),
            pct(r.score.recall),
            pct(r.score.precision),
            "yes" if r.expected else "no",
        ]
        body.append(line + ([r.detail] if with_detail else []))
    return table(header, body)


def code_section(labels: list[LabeledImage], outcomes: dict[str, CodeOutcome]) -> list[str]:
    scores = check_scores(labels, outcomes)
    rows = code_defect_rows(labels, outcomes)
    good = [lab for lab in labels if lab.defect == "good"]
    alarms = sum(bool(outcomes[lab.file].failed) for lab in good)
    text = text_catches(labels, outcomes)
    lines = ["### Per check", ""]
    lines += table(
        ["Check", "TP", "FP", "FN", "Precision", "Recall"],
        (
            [f"`{n}`", str(s.tp), str(s.fp), str(s.fn), pct(s.precision), pct(s.recall)]
            for n, s in scores.items()
            if s.tp + s.fp + s.fn
        ),
    )
    lines += ["", f"Untouched images failing any code check: {alarms} of {len(good)}.", ""]
    lines += ["### Per defect type", "", *_defect_table(rows, with_detail=True)]
    lines += [
        "",
        f"Text defects flagged by the text check (a fail or a suspect for the inspector): "
        f"{text.tp} of {text.tp + text.fn} (recall {pct(text.recall)}); untouched images with "
        f"a text fail or suspect: {text.fp}.",
    ]
    return lines


def inspector_section(
    labels: list[LabeledImage], records: dict[tuple[str, int], InspectorRecord], sizes: list[int]
) -> tuple[list[str], dict]:
    lines: list[str] = []
    summary: dict = {}
    compare = []
    for size in sizes:

        def rejected(label: LabeledImage, size: int = size) -> bool | None:
            record = records.get((label.file, size))
            return None if record is None else not record.passed

        rows = defect_rows(labels, rejected, expected=lambda lab: lab.inspector_should_fail)
        judged = [r for r in records.values() if r.size == size]
        should = [r for r in rows if r.expected]
        caught = sum(r.caught for r in should)
        total = sum(r.images for r in should)
        alarms = rows[0].false_alarms if rows else 0
        good = rows[0].good_images if rows else 0
        cost = sum(r.cost_usd for r in judged)
        recall = Score(caught, alarms, total - caught)
        compare.append(
            [
                f"{size}px",
                str(len(judged)),
                f"{caught}/{total} ({pct(recall.recall)})",
                f"{alarms}/{good}",
                f"${cost / len(judged):.4f}" if judged else "—",
            ]
        )
        summary[str(size)] = {
            "inspected": len(judged),
            "should_fail_caught": caught,
            "should_fail": total,
            "untouched_failed": alarms,
            "untouched": good,
            "cost_usd": cost,
        }
        lines += [f"### Inspector at {size}px", "", *_defect_table(rows, with_detail=False), ""]
    head = table(
        ["Size", "Images", "Should-fail caught", "Untouched failed", "Cost per inspection"],
        compare,
    )
    return ["### Full size against 768px", "", *head, "", *lines], summary


def batch_lines(metrics: list[BatchMetrics]) -> list[str]:
    def row(name: str, values: Iterable[str]) -> list[str]:
        return [name, *values]

    m = metrics
    return table(
        ["Metric", *[x.run_id for x in m]],
        [
            row("Profile", (x.profile for x in m)),
            row("Image model", (x.generator for x in m)),
            row("Inspector", (x.inspector for x in m)),
            row("Rows", (str(x.rows) for x in m)),
            row("Approved", (str(x.approved) for x in m)),
            row(
                "First-try pass rate",
                (f"{pct(x.first_try_rate)} ({x.first_try_reframed} after reframing)" for x in m),
            ),
            row(
                "Regenerations per row (first round)", (f"{x.regenerations_per_row:.2f}" for x in m)
            ),
            row(
                "Skipped by the pipeline",
                (f"{x.pipeline_skips} ({pct(x.skip_rate)}); {x.recovered} recovered" for x in m),
            ),
            row(
                "Skip reasons (last attempt)",
                (_reasons(x) for x in m),
            ),
            row("Cost per approved image", (_money(x.cost_per_approved) for x in m)),
            row("Active time per approved image", (_secs(x.seconds_per_approved) for x in m)),
            row(
                "Passed images a person rejected",
                (
                    f"{x.rejected_by_person} of {x.passed_shown} ({pct(x.rejection_rate)})"
                    for x in m
                ),
            ),
            row("Approved over the inspector", (str(x.overrides) for x in m)),
            row(
                "Approved images with text suspects",
                (f"{x.approved_with_suspects} ({x.suspects_on_approved} suspects)" for x in m),
            ),
            row("Suspects the inspector ruled text", (str(x.text_rulings) for x in m)),
            row(
                "Attempts by reference mode (passed; extra objects)",
                (
                    "; ".join(
                        f"{mode} {s.attempts} ({s.passed}; {s.extra_objects})"
                        for mode, s in sorted(x.modes.items())
                    )
                    for x in m
                ),
            ),
        ],
    )


def _reasons(x: BatchMetrics) -> str:
    return ", ".join(f"{k} {v}" for k, v in x.skip_reasons.most_common()) or "—"


def _rejected(x: BatchMetrics) -> str:
    return f"{x.rejected_by_person} of {x.passed_shown} ({pct(x.rejection_rate)})"


def _money(value: float | None) -> str:
    return "—" if value is None else f"${value:.3f}"


def _secs(value: float | None) -> str:
    return "—" if value is None else f"{value:.0f} s"


def set_header(set_dir: Path, labels: list[LabeledImage], run_id: str | None) -> list[str]:
    """Where a labelled set's images came from, and its size."""
    sources = sorted({lab.source for lab in labels})
    defects = len({lab.defect for lab in labels}) - 1
    origin = (
        f"planted on {len(sources)} approved images from run `{run_id}` "
        f"({', '.join(sources)}), each judged with its own prompt"
        if run_id
        else f"planted on {len(sources)} synthetic studio images"
    )
    return [
        f"Set `{set_dir.name}`: {len(labels)} images, {len(sources)} untouched and "
        f"{defects} planted defects each, {origin}. Code checks at their default settings, "
        f"OCR offline (RapidOCR). Date {date.today().isoformat()}.",
        "",
    ]
