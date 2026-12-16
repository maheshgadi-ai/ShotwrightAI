"""Evaluations: checker accuracy, batch metrics, and the reference-image comparison."""

from shotwright.evals.defect_set import (
    LABEL_COLUMNS,
    LabeledImage,
    Source,
    build_defect_set,
    read_labels,
    sources_from_dir,
    synthetic_sources,
)
from shotwright.evals.defects import DEFECTS, SUBTLE_TEXT, Defect, plant
from shotwright.evals.synthetic import SyntheticImage, render_good

__all__ = [
    "DEFECTS",
    "LABEL_COLUMNS",
    "SUBTLE_TEXT",
    "Defect",
    "LabeledImage",
    "Source",
    "SyntheticImage",
    "build_defect_set",
    "plant",
    "read_labels",
    "render_good",
    "sources_from_dir",
    "synthetic_sources",
]
