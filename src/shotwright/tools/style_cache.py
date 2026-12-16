"""Style cards cached on disk, keyed by the reference image's hash and how it was analysed.

A card is reused only for the same image bytes, analysed by the same model with the same
prompt, so changing any of those analyses the reference again.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

from pydantic import ValidationError

from shotwright.schemas import StyleCard
from shotwright.tools.paths import atomic_write


def card_key(image: bytes, analyser: str) -> str:
    """`<image sha256>-<12 hex of the analyser (model label + prompt)>`."""
    image_hash = hashlib.sha256(image).hexdigest()
    analyser_hash = hashlib.sha256(analyser.encode("utf-8")).hexdigest()[:12]
    return f"{image_hash}-{analyser_hash}"


class StyleCardCache:
    """One JSON file per card in `folder`."""

    def __init__(self, folder: Path) -> None:
        self.folder = folder

    def get(self, key: str) -> StyleCard | None:
        path = self.folder / f"{key}.json"
        try:
            return StyleCard.model_validate_json(path.read_bytes())
        except (FileNotFoundError, ValidationError):
            return None  # missing or unreadable: analyse again

    def put(self, key: str, card: StyleCard) -> None:
        self.folder.mkdir(parents=True, exist_ok=True)
        data = card.model_dump_json(indent=2).encode("utf-8")
        atomic_write(self.folder / f"{key}.json", data, root=self.folder)
