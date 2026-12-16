"""Does the reference help, and does it leak? One image per row in each arm (billed).

Arms: `image` (the reference photo is sent), `card` (its style card is sent as text) and
`none` (neither: the prompt and the style instruction only). Every image gets the code
checks (free) and an inspection, whatever the checks said, so the inspector's
`no_extra_objects` finding is measured on every arm. Each image is saved with its cost
before anything else, and each finished image is a journal line, so an interrupted
evaluation resumes without paying for an image twice.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from agentkit.llm import BudgetExceeded, LLMError

from shotwright.evals.calls import CallRun, run_calls
from shotwright.evals.checker_accuracy import check_image
from shotwright.evals.journal import Journal
from shotwright.evals.models import EvalModels
from shotwright.schemas import InspectorInput, JobConfig, PromptRow, StyleCard
from shotwright.schemas.evals import Arm, ArmRecord
from shotwright.tools.checks import find_subject
from shotwright.tools.checks.imaging import decode
from shotwright.tools.checks.subject import fill_fraction
from shotwright.tools.encode import image_extension
from shotwright.tools.style_cache import StyleCardCache
from shotwright.tools.verdicts import inspector_results

ARMS_FILE = "arms.jsonl"


@dataclass(frozen=True)
class ArmItem:
    arm: Arm
    repeat: int
    row: PromptRow

    @property
    def stem(self) -> str:
        return f"images/r{self.repeat}/{self.arm}/{self.row.no:03d}"


def arm_journal(out: Path) -> Journal[ArmRecord]:
    return Journal(out / ARMS_FILE, ArmRecord)


def latest_arms(out: Path) -> dict[tuple[str, int, int], ArmRecord]:
    """The latest record of each (arm, repeat, row)."""
    return {(r.arm, r.repeat, r.no): r for r in arm_journal(out).load()}


def plan_arms(rows: list[PromptRow], arms: list[Arm], repeats: int) -> list[ArmItem]:
    """Every (repeat, arm, row), rows in ascending `no`."""
    ordered = sorted(rows, key=lambda r: r.no)
    return [ArmItem(a, k, r) for k in range(1, repeats + 1) for a in arms for r in ordered]


def pending_arms(out: Path, items: list[ArmItem]) -> list[ArmItem]:
    done = latest_arms(out)
    return [
        i
        for i in items
        if (rec := done.get((i.arm, i.repeat, i.row.no))) is None or not rec.inspected
    ]


def prepare_cards(
    models: EvalModels, job: JobConfig, folders: set[str], cache_dir: Path
) -> tuple[dict[str, StyleCard], float]:
    cache, cards, cost = StyleCardCache(cache_dir), {}, 0.0
    for folder in sorted(folders):
        analysis = models.analyst.analyse(folder, job.references[folder], cache)
        cards[folder], cost = analysis.card, cost + analysis.cost.cost_usd
    return cards, cost


def _saved_image(out: Path, item: ArmItem) -> tuple[Path, float] | None:
    """An image paid for in an earlier session, with its cost."""
    meta = out / f"{item.stem}.json"
    if not meta.is_file():
        return None
    data = json.loads(meta.read_text(encoding="utf-8"))
    path = out / data["file"]
    return (path, float(data["cost_usd"])) if path.is_file() else None


def _generate(
    models: EvalModels, job: JobConfig, out: Path, item: ArmItem, card: StyleCard
) -> tuple[Path, float]:
    saved = _saved_image(out, item)
    if saved is not None:
        return saved
    result = models.generator(job).generate(
        item.row.prompt, job.references[item.row.folder], mode=item.arm, style_card=card
    )
    path = out / f"{item.stem}.{image_extension(result.data)}"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(result.data)
    meta = {"file": path.relative_to(out).as_posix(), "cost_usd": result.cost_usd}
    (out / f"{item.stem}.json").write_text(json.dumps(meta) + "\n", encoding="utf-8")
    return path, result.cost_usd


def measure(path: Path, job: JobConfig) -> tuple[float | None, tuple[int, int, int] | None]:
    """The subject's fill and the measured background colour."""
    pixels, _ = decode(path.read_bytes())
    if pixels is None:
        return None, None
    subject = find_subject(pixels, job.checks)
    return (fill_fraction(subject) if subject.found else None), subject.background


def run_arms(
    out: Path,
    job: JobConfig,
    rows: list[PromptRow],
    *,
    models: EvalModels,
    arms: list[Arm],
    repeats: int,
    concurrency: int,
    detector=None,
    on_line: Callable[[str], None] = lambda _line: None,
) -> CallRun:
    """Make, check and inspect every image not yet done."""
    out.mkdir(parents=True, exist_ok=True)
    todo = pending_arms(out, plan_arms(rows, arms, repeats))
    if not todo:
        return CallRun()
    folders = {i.row.folder for i in todo}
    cards, analysis = prepare_cards(models, job, folders, out / ".style-cards")
    if analysis:
        _add(out / "analysis.json", analysis)
    journal = arm_journal(out)

    def call(item: ArmItem) -> None:
        row, card = item.row, cards[item.row.folder]
        base = {"arm": item.arm, "repeat": item.repeat, "no": row.no, "folder": row.folder}
        try:
            path, image_cost = _generate(models, job, out, item, card)
        except BudgetExceeded:
            raise
        except LLMError as exc:
            journal.append(ArmRecord(**base, error=f"generation failed: {exc}"))
            on_line(f"{row.no} [{item.arm} r{item.repeat}] — generation failed: {exc}")
            return
        failed, _suspects, _fill = check_image(path, row.prompt, job.checks, detector)
        fill, background = measure(path, job)
        record = ArmRecord(
            **base,
            file=path.relative_to(out).as_posix(),
            code_failed=failed,
            fill=fill,
            background_rgb=background,
            image_cost_usd=image_cost,
        )
        try:
            inspection = models.inspector.run(
                InspectorInput(
                    prompt=row.prompt,
                    style_card=card,
                    style_instruction=job.style_instruction,
                    image_path=str(path),
                )
            )
        except BudgetExceeded:
            journal.append(record)
            raise
        except LLMError as exc:
            journal.append(record.model_copy(update={"error": f"inspection failed: {exc}"}))
            return
        results = inspector_results(inspection.verdict)
        extra = next(
            (c.detail for c in results if c.name == "no_extra_objects" and not c.passed), ""
        )
        record = record.model_copy(
            update={
                "inspected": True,
                "inspector_failed": [c.name for c in results if not c.passed],
                "extra_objects": extra,
                "inspection_cost_usd": inspection.cost.cost_usd,
            }
        )
        journal.append(record)
        failures = record.code_failed + record.inspector_failed
        state = "fail: " + ", ".join(failures) if failures else "pass"
        on_line(f"{row.no} [{item.arm} r{item.repeat}] — {state}")

    return run_calls(todo, call, concurrency=concurrency)


def analysis_cost(out: Path) -> float:
    path = out / "analysis.json"
    return float(json.loads(path.read_text())["cost_usd"]) if path.is_file() else 0.0


def _add(path: Path, cost: float) -> None:
    total = (float(json.loads(path.read_text())["cost_usd"]) if path.is_file() else 0.0) + cost
    path.write_text(json.dumps({"cost_usd": total}) + "\n", encoding="utf-8")
