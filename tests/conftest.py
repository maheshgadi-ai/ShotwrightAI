"""Isolate every test from the developer's environment: no `.env`, no keys, no overrides.

Live tests (`pytest -m live`) are the one exception: the API keys are captured here at
import time, from the environment or the repository's `.env`, and put back only for tests
marked `live`. Every other test runs with no keys at all.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from shotwright.config import Settings

ROOT = Path(__file__).resolve().parents[1]
LIVE_KEYS = {"OPENAI_API_KEY": "openai", "ANTHROPIC_API_KEY": "anthropic"}


def _capture_keys() -> dict[str, str]:
    from_file = Settings(_env_file=ROOT / ".env")
    captured = {}
    for name, provider in LIVE_KEYS.items():
        value = os.environ.get(name) or from_file.api_key(provider)
        if value:
            captured[name] = value
    return captured


_CAPTURED = _capture_keys()

_PREFIXES = ("MODEL__", "SHOTWRIGHT_", "LANGFUSE_")
_NAMES = {
    "OPENAI_API_KEY",
    "ANTHROPIC_API_KEY",
    "MODELS_CONFIG_PATH",
    "LLM_PROVIDER",
    "OPENAI_MODEL",
    "ANTHROPIC_MODEL",
    "IMAGE_MODEL",
    "LOG_LEVEL",
}


@pytest.fixture(autouse=True)
def isolated_environment(
    request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    for name in list(os.environ):
        if name in _NAMES or name.startswith(_PREFIXES):
            monkeypatch.delenv(name, raising=False)
    monkeypatch.chdir(tmp_path)  # so a developer's `.env` is never read
    if request.node.get_closest_marker("live"):
        missing = sorted(set(LIVE_KEYS) - set(_CAPTURED))
        if missing:
            pytest.skip(f"live test needs {', '.join(missing)}")
        for name, value in _CAPTURED.items():
            monkeypatch.setenv(name, value)


GOOD_CSV = (
    "no,folder,file_name,prompt,done,notes\n"
    '2,products,bananas.jpg,"Ripe bananas on a pure white background.",,keep me\n'
    '1,products,apples.jpg,"Red apples on a pure white background.",,\n'
    '3,categories,fruit.png,"A fruit arrangement on a pure white background.",yes,\n'
)


def write_image(path: Path, fmt: str = "JPEG", size: tuple[int, int] = (64, 64)) -> Path:
    """Write a small real image (a reference stand-in)."""
    from PIL import Image

    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, (240, 240, 240)).save(path, fmt)
    return path


@pytest.fixture
def make_job(tmp_path: Path):
    """Build a job folder: CSV, reference images and job.yaml. Returns the job.yaml path."""

    def build(
        csv_text: str = GOOD_CSV,
        *,
        references: dict[str, str] | None = None,
        extra_yaml: str = "",
        csv_bytes: bytes | None = None,
    ) -> Path:
        folder = tmp_path / "job"
        folder.mkdir(exist_ok=True)
        (folder / "prompts.csv").write_bytes(csv_bytes or csv_text.encode("utf-8"))
        references = references or {"products": "ref-products.jpg", "categories": "ref-cat.png"}
        for name in references.values():
            fmt = "PNG" if name.endswith(".png") else "JPEG"
            write_image(folder / name, fmt)
        refs = "".join(f"  {k}: {v}\n" for k, v in references.items())
        (folder / "job.yaml").write_text(
            f"name: test-job\ncsv: prompts.csv\nreferences:\n{refs}{extra_yaml}",
            encoding="utf-8",
        )
        return folder / "job.yaml"

    return build


@pytest.fixture
def image_writer():
    """`write_image(path, fmt="JPEG", size=(64, 64))` as a fixture."""
    return write_image
