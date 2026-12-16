"""Checker accuracy: the code checks over a labelled set (free), then the inspector over the
same images, at one or more sizes (billed; see `inspector_eval`).

The code results are saved as `code-results.jsonl` in the set, so the inspector pass gets
the same weak text hits a run would have given it, without running OCR again.
"""

from __future__ import annotations

from pathlib import Path

from PIL import Image

from shotwright.evals.defect_set import LabeledImage, read_labels
from shotwright.schemas import CheckSettings
from shotwright.schemas.evals import CodeOutcome
from shotwright.tools.checks import TextDetector, find_subject, run_checks
from shotwright.tools.checks.imaging import decode
from shotwright.tools.checks.subject import fill_fraction

CODE_RESULTS = "code-results.jsonl"


def image_side(path: Path) -> int:
    with Image.open(path) as image:
        return image.size[0]


def check_image(
    path: Path, prompt: str, settings: CheckSettings, detector: TextDetector | None
) -> tuple[list[str], list, float | None]:
    """(failed check names, weak text hits, fill) for one image file."""
    data = path.read_bytes()
    results = run_checks(
        data, prompt=prompt, size=image_side(path), settings=settings, detector=detector
    )
    failed = [r.name for r in results if not r.passed]
    suspects = [s for r in results if r.name == "text" for s in r.suspects]
    pixels, _ = decode(data)
    fill = None
    if pixels is not None:
        subject = find_subject(pixels, settings)
        fill = fill_fraction(subject) if subject.found else None
    return failed, suspects, fill


def run_code_checks(
    set_dir: Path,
    *,
    settings: CheckSettings | None = None,
    detector: TextDetector | None = None,
    on_image=lambda _label, _outcome: None,
) -> tuple[list[LabeledImage], dict[str, CodeOutcome]]:
    """Every code check on every image of the set; saved to `code-results.jsonl`."""
    settings = settings or CheckSettings()
    labels = read_labels(set_dir)
    outcomes: dict[str, CodeOutcome] = {}
    lines = []
    for label in labels:
        failed, suspects, fill = check_image(set_dir / label.file, label.prompt, settings, detector)
        outcome = CodeOutcome(file=label.file, failed=failed, suspects=suspects, fill=fill)
        outcomes[label.file] = outcome
        lines.append(outcome.model_dump_json())
        on_image(label, outcome)
    (set_dir / CODE_RESULTS).write_text("\n".join(lines) + "\n", encoding="utf-8")
    return labels, outcomes


def load_code_results(set_dir: Path) -> dict[str, CodeOutcome] | None:
    """The saved code results, or None if the set hasn't been checked yet."""
    path = set_dir / CODE_RESULTS
    if not path.is_file():
        return None
    outcomes = [
        CodeOutcome.model_validate_json(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    return {o.file: o for o in outcomes}
