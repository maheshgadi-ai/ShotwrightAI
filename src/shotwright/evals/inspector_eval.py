"""The inspector over a labelled set, at full size and smaller (billed).

Each image is inspected as a run would inspect it: with its row's prompt, the style card of
its folder's reference, the job's style instruction, and the weak text hits the code checks
found (their boxes scaled with the image). A smaller size is a resized copy (Lanczos); the
inspector sees nothing else different. Results go to a journal, one line per call, so the
evaluation resumes where it stopped.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path

from agentkit.llm import BudgetExceeded, LLMError
from PIL import Image

from shotwright.evals.calls import CallRun, run_calls
from shotwright.evals.checker_accuracy import image_side, load_code_results
from shotwright.evals.defect_set import LabeledImage, read_labels
from shotwright.evals.journal import Journal
from shotwright.evals.models import EvalModels
from shotwright.evals.sources import SetSource
from shotwright.schemas import InspectorInput, StyleCard, TextSuspect
from shotwright.schemas.evals import CodeOutcome, InspectorRecord
from shotwright.tools.style_cache import StyleCardCache
from shotwright.tools.verdicts import inspector_results, judge_counts, rule_on_suspects

COUNT_TOLERANCE = 1  # the default `checks.count_tolerance`


class EvalSetError(ValueError):
    """The set can't be inspected (no source run, or not checked yet)."""


def journal_for(set_dir: Path, profile: str) -> Journal[InspectorRecord]:
    return Journal(set_dir / f"inspector-{profile}.jsonl", InspectorRecord)


def pending(set_dir: Path, profile: str, sizes: list[int]) -> list[tuple[LabeledImage, int]]:
    """(image, size) pairs not yet inspected successfully on `profile`."""
    done = {(r.file, r.size) for r in journal_for(set_dir, profile).load() if r.passed is not None}
    return [(lab, s) for lab in read_labels(set_dir) for s in sizes if (lab.file, s) not in done]


def require_source(set_dir: Path) -> tuple[SetSource, dict[str, CodeOutcome]]:
    source = SetSource.load(set_dir)
    if source is None:
        raise EvalSetError(
            "this set has no source run, so its images have no real prompts or references; "
            "build it with `shotwright eval defects <out> --run <run>`"
        )
    outcomes = load_code_results(set_dir)
    if outcomes is None:
        raise EvalSetError("run `shotwright eval checks` on the set first (free)")
    return source, outcomes


def sized(set_dir: Path, file: str, size: int) -> Path:
    """The image at `size` pixels: the file itself, or a resized copy kept in the set."""
    path = set_dir / file
    if image_side(path) == size:
        return path
    copy = set_dir / "resized" / str(size) / Path(file).name
    if not copy.is_file():
        copy.parent.mkdir(parents=True, exist_ok=True)
        with Image.open(path) as image:
            image.convert("RGB").resize((size, size), Image.Resampling.LANCZOS).save(copy, "PNG")
    return copy


def scaled(suspects: list[TextSuspect], factor: float) -> list[TextSuspect]:
    def box(b: tuple[int, int, int, int]) -> tuple[int, int, int, int]:
        left, top, right, bottom = (round(v * factor) for v in b)
        return left, top, right, bottom

    return [s.model_copy(update={"box": box(s.box)}) for s in suspects]


def style_cards(
    models: EvalModels, source: SetSource, folders: set[str], cache_dir: Path
) -> tuple[dict[str, StyleCard], float]:
    """The style card of each folder's reference, and what analysing them cost."""
    cache = StyleCardCache(cache_dir)
    cards, cost = {}, 0.0
    for folder in sorted(folders):
        analysis = models.analyst.analyse(folder, source.references[folder], cache)
        cards[folder] = analysis.card
        cost += analysis.cost.cost_usd
    return cards, cost


def inspect_set(
    set_dir: Path,
    *,
    models: EvalModels,
    profile: str,
    sizes: list[int],
    concurrency: int,
    cache_dir: Path,
    on_line: Callable[[str], None] = lambda _line: None,
) -> CallRun:
    """Inspect every image of the set at each size not yet done on `profile`."""
    source, outcomes = require_source(set_dir)
    todo = pending(set_dir, profile, sizes)
    if not todo:
        return CallRun()
    cards, analysis_cost = style_cards(models, source, {lab.folder for lab, _ in todo}, cache_dir)
    if analysis_cost:
        _add_analysis_cost(set_dir, profile, analysis_cost)
    journal = journal_for(set_dir, profile)

    def call(item: tuple[LabeledImage, int]) -> None:
        label, size = item
        native = image_side(set_dir / label.file)
        suspects = scaled(outcomes[label.file].suspects, size / native)
        try:
            inspection = models.inspector.run(
                InspectorInput(
                    prompt=label.prompt,
                    style_card=cards[label.folder],
                    style_instruction=source.style_instruction,
                    image_path=str(sized(set_dir, label.file, size)),
                    text_suspects=suspects,
                )
            )
        except BudgetExceeded:
            raise
        except LLMError as exc:
            journal.append(InspectorRecord(file=label.file, size=size, error=str(exc)))
            on_line(f"{label.file} @ {size}px — call failed: {exc}")
            return
        verdict = inspection.verdict
        results = [*inspector_results(verdict)]
        results.append(judge_counts(verdict.counts, label.prompt, COUNT_TOLERANCE))
        if suspects:
            results.append(rule_on_suspects(suspects, verdict))
        failed = [r.name for r in results if not r.passed]
        journal.append(
            InspectorRecord(
                file=label.file,
                size=size,
                passed=not failed,
                failed=failed,
                cost_usd=inspection.cost.cost_usd,
            )
        )
        on_line(
            f"{label.file} @ {size}px — {'pass' if not failed else 'fail: ' + ', '.join(failed)}"
        )

    return run_calls(todo, call, concurrency=concurrency)


def latest(set_dir: Path, profile: str) -> dict[tuple[str, int], InspectorRecord]:
    """The latest successful record of each (file, size)."""
    found: dict[tuple[str, int], InspectorRecord] = {}
    for record in journal_for(set_dir, profile).load():
        if record.passed is not None:
            found[(record.file, record.size)] = record
    return found


def analysis_cost(set_dir: Path, profile: str) -> float:
    path = set_dir / f"inspector-{profile}-analysis.json"
    return float(json.loads(path.read_text())["cost_usd"]) if path.is_file() else 0.0


def _add_analysis_cost(set_dir: Path, profile: str, cost: float) -> None:
    path = set_dir / f"inspector-{profile}-analysis.json"
    total = analysis_cost(set_dir, profile) + cost
    path.write_text(json.dumps({"cost_usd": total}) + "\n", encoding="utf-8")
