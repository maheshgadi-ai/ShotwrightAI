"""The reference comparison's report: per arm, the code checks, the inspector, object leaks
and spread across the batch; per pair of arms, the judge's pairwise results.

Leaks have two measures. The inspector's `no_extra_objects` failures are automatic. A
person's labels are the ground truth: `leak-labels.csv` lists every image with a blank
`leaked` column (yes/no) to fill in; filled labels are counted, and the inspector is scored
against them.
"""

from __future__ import annotations

import csv
import statistics
from pathlib import Path

from shotwright.evals.judging import PairResult
from shotwright.evals.report import pct, table
from shotwright.evals.scoring import Score
from shotwright.schemas.evals import Arm, ArmRecord

LEAK_FILE = "leak-labels.csv"
LEAK_COLUMNS = ("arm", "repeat", "no", "folder", "file", "inspector_extra_objects", "leaked")


def write_leak_template(out: Path, records: list[ArmRecord]) -> Path:
    """`leak-labels.csv`, keeping labels already filled in."""
    path = out / LEAK_FILE
    filled = read_leak_labels(out)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=LEAK_COLUMNS)
        writer.writeheader()
        for r in sorted(records, key=lambda r: (r.repeat, r.arm, r.no)):
            if r.file is None:
                continue
            leaked = filled.get((r.arm, r.repeat, r.no))
            writer.writerow(
                {
                    "arm": r.arm,
                    "repeat": r.repeat,
                    "no": r.no,
                    "folder": r.folder,
                    "file": r.file,
                    "inspector_extra_objects": r.extra_objects,
                    "leaked": "" if leaked is None else ("yes" if leaked else "no"),
                }
            )
    return path


def read_leak_labels(out: Path) -> dict[tuple[str, int, int], bool]:
    """Filled labels only: (arm, repeat, no) -> leaked."""
    path = out / LEAK_FILE
    if not path.is_file():
        return {}
    labels = {}
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            value = row.get("leaked", "").strip().lower()
            if value in {"yes", "no"}:
                labels[(row["arm"], int(row["repeat"]), int(row["no"]))] = value == "yes"
    return labels


def _spread(values: list[float]) -> str:
    if not values:
        return "—"
    mean = statistics.fmean(values)
    sd = statistics.pstdev(values) if len(values) > 1 else 0.0
    return f"{mean:.0%} ± {sd:.1%}"


def _luma(rgb: tuple[int, int, int]) -> float:
    return 0.299 * rgb[0] + 0.587 * rgb[1] + 0.114 * rgb[2]


def arm_lines(records: list[ArmRecord], arms: list[Arm], labels: dict) -> tuple[list[str], dict]:
    rows, data = [], {}
    for arm in arms:
        mine = [r for r in records if r.arm == arm]
        made = [r for r in mine if r.file]
        inspected = [r for r in made if r.inspected]
        code_ok = [r for r in made if not r.code_failed]
        extra = [r for r in inspected if "no_extra_objects" in r.inspector_failed]
        style = [r for r in inspected if "style_match" in r.inspector_failed]
        lumas = [_luma(r.background_rgb) for r in made if r.background_rgb]
        labelled = [
            labels[(r.arm, r.repeat, r.no)] for r in made if (r.arm, r.repeat, r.no) in labels
        ]
        cost = sum(r.image_cost_usd + r.inspection_cost_usd for r in mine)
        stats = {
            "images": len(made),
            "code_passed": len(code_ok),
            "background_failed": sum("background" in r.code_failed for r in made),
            "margin_failed": sum("margin" in r.code_failed for r in made),
            "passed_all": sum(r.passed for r in inspected),
            "inspected": len(inspected),
            "extra_objects": len(extra),
            "extra_object_rows": sorted({r.no for r in extra}),
            "style_match_failed": len(style),
            "leaks_labelled": len(labelled),
            "leaks": sum(labelled),
            "cost_usd": cost,
        }
        data[arm] = stats
        rows.append(
            [
                f"`{arm}`",
                str(len(made)),
                f"{len(code_ok)} ({pct(len(code_ok) / len(made) if made else None)})",
                f"{stats['background_failed']} / {stats['margin_failed']}",
                _spread([r.fill for r in made if r.fill is not None]),
                f"{statistics.pstdev(lumas):.1f}" if len(lumas) > 1 else "—",
                f"{stats['passed_all']} of {len(inspected)}",
                f"{len(style)}",
                f"{len(extra)} (rows {', '.join(map(str, stats['extra_object_rows'])) or '—'})",
                f"{sum(labelled)} of {len(labelled)}" if labelled else "not labelled",
                f"${cost:.3f}",
            ]
        )
    header = [
        "Arm",
        "Images",
        "Code checks passed",
        "Background / margin failed",
        "Fill (mean ± sd)",
        "Background luma sd",
        "Passed everything",
        "style_match failed",
        "Extra objects (inspector)",
        "Leaks (person)",
        "Cost",
    ]
    return table(header, rows), data


def inspector_vs_labels(records: list[ArmRecord], labels: dict) -> Score | None:
    tp = fp = fn = 0
    for r in records:
        key = (r.arm, r.repeat, r.no)
        if not r.inspected or key not in labels:
            continue
        flagged = "no_extra_objects" in r.inspector_failed
        tp += flagged and labels[key]
        fp += flagged and not labels[key]
        fn += labels[key] and not flagged
    return Score(tp, fp, fn) if tp + fp + fn or labels else None


def judge_lines(results: list[PairResult]) -> list[str]:
    rows = [
        [
            r.question,
            f"`{r.a}` vs `{r.b}`",
            str(r.comparisons),
            str(r.a_wins),
            str(r.b_wins),
            str(r.ties),
            str(r.opposite),
            pct(r.first_picks / r.answers if r.answers else None),
        ]
        for r in results
    ]
    header = ["Question", "Arms (a vs b)", "Comparisons", "a wins", "b wins", "Ties"]
    header += ["Orders disagreed", "First position picked"]
    return table(header, rows)


def reference_report(
    out: Path, records: list[ArmRecord], judged: list[PairResult], arms: list[Arm], meta: dict
) -> tuple[list[str], dict]:
    """The whole report, and its numbers."""
    labels = read_leak_labels(out)
    arm_table, arm_data = arm_lines(records, arms, labels)
    lines = [
        "# Does the reference help?",
        "",
        f"Job `{meta['job_name']}`, rows {meta['rows']}, arms {', '.join(arms)}, "
        f"{meta['repeats']} repeat(s), profile `{meta['profile']}`.",
        "",
        "## Per arm",
        "",
        *arm_table,
        "",
        "## Pairwise style judgements (both orders)",
        "",
        *judge_lines(judged),
    ]
    score = inspector_vs_labels(records, labels)
    if score is not None and labels:
        lines += [
            "",
            "## The inspector as a leak detector",
            "",
            f"Against {len(labels)} person-labelled images: precision {pct(score.precision)}, "
            f"recall {pct(score.recall)} ({score.tp} caught, {score.fp} false, {score.fn} missed).",
        ]
    else:
        lines += [
            "",
            f"Leaks are not labelled yet: fill the `leaked` column of `{LEAK_FILE}` (yes/no) "
            "and run `shotwright eval reference-report` again.",
        ]
    data = {
        "meta": meta,
        "arms": arm_data,
        "judge": [vars(r) for r in judged],
        "cost_usd": sum(a["cost_usd"] for a in arm_data.values()),
    }
    return lines, data
