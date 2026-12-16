"""Build the labelled checker-accuracy set: good images plus every planted defect.

Writes `images/<source>__<defect>.png` (`__good` for the untouched image) and
`labels.csv`. The same sources and seed always give byte-identical files.
"""

from __future__ import annotations

import csv
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

from PIL import Image

from shotwright.evals.defects import DEFECTS, plant
from shotwright.evals.synthetic import render_good
from shotwright.tools.names import ALLOWED_EXTENSIONS

LABEL_COLUMNS = (
    "file",
    "source",
    "defect",
    "prompt",
    "expected_code_failures",
    "allowed_code_failures",
    "inspector_should_fail",
    "code_may_miss",
    "folder",
)
DEFAULT_PROMPT = (
    "Product photo on a pure white background, soft studio light, a gentle shadow beneath, "
    "filling about 70% of the frame, centred. No text."
)


@dataclass(frozen=True)
class Source:
    """A good image, and the prompt it answers (used for the expected background)."""

    name: str
    image: Image.Image
    prompt: str
    folder: str = ""  # the run folder whose reference it was made with ("" if none)


@dataclass(frozen=True)
class LabeledImage:
    file: str
    source: str
    defect: str  # "good" for the untouched image
    prompt: str
    expected_code_failures: frozenset[str]
    allowed_code_failures: frozenset[str]
    inspector_should_fail: bool
    code_may_miss: bool = False
    folder: str = ""

    def row(self) -> dict[str, str]:
        return {
            "file": self.file,
            "source": self.source,
            "defect": self.defect,
            "prompt": self.prompt,
            "expected_code_failures": ";".join(sorted(self.expected_code_failures)),
            "allowed_code_failures": ";".join(sorted(self.allowed_code_failures)),
            "inspector_should_fail": "yes" if self.inspector_should_fail else "no",
            "code_may_miss": "yes" if self.code_may_miss else "no",
            "folder": self.folder,
        }

    @classmethod
    def from_row(cls, row: dict[str, str]) -> LabeledImage:
        def names(value: str) -> frozenset[str]:
            return frozenset(n for n in value.split(";") if n)

        return cls(
            file=row["file"],
            source=row["source"],
            defect=row["defect"],
            prompt=row["prompt"],
            expected_code_failures=names(row["expected_code_failures"]),
            allowed_code_failures=names(row["allowed_code_failures"]),
            inspector_should_fail=row["inspector_should_fail"] == "yes",
            code_may_miss=row["code_may_miss"] == "yes",
            folder=row.get("folder", ""),
        )


def synthetic_sources(count: int, *, seed: int = 0, size: int = 1024) -> list[Source]:
    """`count` synthetic good images, seeds `seed` .. `seed + count - 1`."""
    return [
        Source(g.name, g.image, g.prompt)
        for g in (render_good(seed + i, size) for i in range(count))
    ]


def sources_from_dir(folder: Path, prompt: str = DEFAULT_PROMPT) -> list[Source]:
    """Every image in `folder` (sorted by name), all answering the same `prompt`."""
    files = sorted(p for p in folder.iterdir() if p.suffix.lower() in ALLOWED_EXTENSIONS)
    sources = []
    for path in files:
        with Image.open(path) as image:
            sources.append(Source(path.stem, image.convert("RGB"), prompt))
    return sources


def build_defect_set(
    sources: Iterable[Source], out_dir: Path, *, seed: int = 0, defects: Iterable[str] = DEFECTS
) -> list[LabeledImage]:
    """Write every source untouched and with each defect planted, plus `labels.csv`."""
    images_dir = out_dir / "images"
    images_dir.mkdir(parents=True, exist_ok=True)
    chosen = list(defects)
    labels: list[LabeledImage] = []
    for source in sources:
        variants: list[tuple[str, Image.Image]] = [("good", source.image)]
        variants += [(name, plant(source.image, name, seed=seed)) for name in chosen]
        for defect, image in variants:
            file = f"images/{source.name}__{defect}.png"
            image.save(out_dir / file, "PNG")
            spec = DEFECTS.get(defect)
            labels.append(
                LabeledImage(
                    file=file,
                    source=source.name,
                    defect=defect,
                    prompt=source.prompt,
                    expected_code_failures=spec.expected if spec else frozenset(),
                    allowed_code_failures=spec.allowed if spec else frozenset(),
                    inspector_should_fail=spec.inspector if spec else False,
                    code_may_miss=spec.code_may_miss if spec else False,
                    folder=source.folder,
                )
            )
    with (out_dir / "labels.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=LABEL_COLUMNS)
        writer.writeheader()
        writer.writerows(label.row() for label in labels)
    return labels


def read_labels(set_dir: Path) -> list[LabeledImage]:
    """The labelled images of a set written by `build_defect_set`, in file order."""
    with (set_dir / "labels.csv").open(newline="", encoding="utf-8") as handle:
        return [LabeledImage.from_row(row) for row in csv.DictReader(handle)]
