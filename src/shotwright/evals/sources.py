"""Good images from a finished run, as sources for the planted-defect set.

Real approved images give the inspector something it can judge: each keeps its own prompt
and the run's reference for its folder, so the set can be inspected exactly as a run would.
The set folder records where it came from in `source.json`, with the references and the
style instruction copied in, so it is self-contained.
"""

from __future__ import annotations

import json
import shutil
from dataclasses import dataclass
from pathlib import Path

from PIL import Image

from shotwright.evals.defect_set import Source
from shotwright.schemas import PromptRow
from shotwright.tools.csv_io import read_prompt_csv
from shotwright.tools.run_store import RunStateError, RunStore

SOURCE_FILE = "source.json"
APPROVED = frozenset({"approved", "needs_review"})


@dataclass(frozen=True)
class SetSource:
    """Where a labelled set came from: what the inspector needs to judge it like a run."""

    run_id: str
    style_instruction: str
    references: dict[str, Path]  # folder -> copied reference, inside the set

    @classmethod
    def load(cls, set_dir: Path) -> SetSource | None:
        path = set_dir / SOURCE_FILE
        if not path.is_file():
            return None
        data = json.loads(path.read_text(encoding="utf-8"))
        refs = {folder: set_dir / rel for folder, rel in data["references"].items()}
        return cls(data["run_id"], data["style_instruction"], refs)


def sources_from_run(run_dir: Path, nos: list[int] | None = None) -> list[Source]:
    """The chosen image of each approved row (or `nos`), as stored before any export
    whitening, with the row's own prompt and folder. Rows in `no` order."""
    store = RunStore.load(run_dir)
    prompts = {row.no: row.prompt for row in _rows(store)}
    sources = []
    for row in store.state.rows:
        chosen = row.chosen
        if row.status not in APPROVED or chosen is None or chosen.image_file is None:
            continue
        if nos is not None and row.no not in nos:
            continue
        if row.reference:
            raise RunStateError(
                f"row {row.no} has its own reference image; a defect set holds one per folder"
            )
        with Image.open(run_dir / chosen.image_file) as image:
            picture = image.convert("RGB")
        sources.append(Source(f"row-{row.no:03d}", picture, prompts[row.no], row.folder))
    return sources


def write_set_source(run_dir: Path, set_dir: Path) -> SetSource:
    """Copy the run's references and style instruction into the set, as `source.json`."""
    store = RunStore.load(run_dir)
    job = store.job()
    (set_dir / "references").mkdir(parents=True, exist_ok=True)
    refs: dict[str, str] = {}
    for folder, path in job.references.items():
        rel = f"references/{folder}{path.suffix.lower()}"
        shutil.copyfile(path, set_dir / rel)
        refs[folder] = rel
    data = {
        "run_id": store.state.run_id,
        "style_instruction": job.style_instruction,
        "references": refs,
    }
    (set_dir / SOURCE_FILE).write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    loaded = SetSource.load(set_dir)
    assert loaded is not None
    return loaded


def _rows(store: RunStore) -> list[PromptRow]:
    job = store.job()  # its csv is the run's own copy
    parsed, _ = read_prompt_csv(job.csv, job.columns)
    if parsed is None:
        raise RunStateError(f"{store.run_dir}: the run's CSV can't be read")
    return parsed.rows
