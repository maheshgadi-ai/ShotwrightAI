"""The `job.yaml` schema: which CSV, which references, image and output settings, limits."""

from __future__ import annotations

from importlib.resources import files
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from shotwright.schemas.catalog import PromptRow
from shotwright.schemas.checks import CheckSettings
from shotwright.schemas.run_state import ReferenceMode

ImageFormat = Literal["jpeg", "png", "webp"]
OutputFormat = Literal["auto", "jpeg", "png", "webp"]

# File extensions a CSV `file_name` may use, and the format each one is written in.
EXTENSION_FORMATS: dict[str, ImageFormat] = {
    ".jpg": "jpeg",
    ".jpeg": "jpeg",
    ".png": "png",
    ".webp": "webp",
}


def default_style_instruction() -> str:
    """The fixed style instruction sent beside every prompt unless `job.yaml` sets one."""
    text = files("shotwright.prompts").joinpath("style_instruction.txt").read_text("utf-8")
    return text.strip()


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ColumnMap(_Strict):
    """CSV header for each field, for CSVs whose columns are named differently."""

    no: str = "no"
    folder: str = "folder"
    file_name: str = "file_name"
    prompt: str = "prompt"
    done: str = "done"
    reference: str = "reference"


class ImageSettings(_Strict):
    """Size of every generated image; always square."""

    size: str = Field(default="1024x1024", pattern=r"^\d+x\d+$")

    @field_validator("size")
    @classmethod
    def _square(cls, value: str) -> str:
        width, height = (int(part) for part in value.split("x"))
        if width != height:
            raise ValueError(f"size must be square, got {value}")
        if not 256 <= width <= 4096:
            raise ValueError(f"size must be between 256 and 4096 pixels, got {value}")
        return value

    @property
    def pixels(self) -> int:
        """Width (and height) in pixels."""
        return int(self.size.split("x")[0])


class OutputSettings(_Strict):
    """How approved images are written.

    `auto` writes each image in the format its file name's extension names. A fixed format
    requires every file name to use that format's extension.
    """

    format: OutputFormat = "auto"
    quality: int = Field(default=90, ge=1, le=100)  # JPEG and WebP only
    # Map the measured near-white background to pure white (255) in exported files only;
    # the subject and its shadow are left as they are.
    whiten_background: bool = False


class GenerationSettings(_Strict):
    """Concurrency, retries, and the hard cost cap for one run."""

    concurrency: int = Field(default=3, ge=1, le=16)
    max_regenerations: int = Field(default=2, ge=0, le=10)
    max_cost_usd: float = Field(default=10.0, gt=0)
    # image: the reference photo is sent as a style input. card: no image; its style card's
    # light, angle, shadow and background are sent as text (for references whose objects
    # leak into the images).
    reference_mode: ReferenceMode = "image"


class ReframeSettings(_Strict):
    """Shrink and re-centre an image that is intact but framed too tightly, instead of
    regenerating it. `reframe: false` in job.yaml turns it off; a mapping sets the details."""

    enabled: bool = True
    # The subject's longer side after reframing, as a fraction of the frame side.
    target_fill: float = Field(default=0.70, gt=0, lt=1)
    # Refused if the subject's longer side would end up shorter than this many pixels.
    min_subject_px: int = Field(default=512, ge=16)
    # Refused if the subject comes closer than this to any edge (it may be cut off there).
    edge_clearance: float = Field(default=0.005, ge=0, lt=0.1)
    # Also shrink a *passing* image whose fill is above target_fill + fill_band, so every
    # image in a batch shows its subject at about the same size.
    normalize_fill: bool = True
    fill_band: float = Field(default=0.05, ge=0, lt=0.5)

    @model_validator(mode="before")
    @classmethod
    def _from_bool(cls, value: object) -> object:
        return {"enabled": value} if isinstance(value, bool) else value


class JobConfig(_Strict):
    """A parsed `job.yaml`. Relative paths are resolved against the file's folder on load."""

    name: str = Field(min_length=1, max_length=64, pattern=r"^[A-Za-z0-9][A-Za-z0-9 _.-]*$")
    csv: Path
    references: dict[str, Path] = Field(min_length=1)
    # Where the CSV's optional per-row `reference` paths are looked up.
    reference_dir: Path | None = None
    columns: ColumnMap = Field(default_factory=ColumnMap)
    image: ImageSettings = Field(default_factory=ImageSettings)
    output: OutputSettings = Field(default_factory=OutputSettings)
    generation: GenerationSettings = Field(default_factory=GenerationSettings)
    checks: CheckSettings = Field(default_factory=CheckSettings)
    reframe: ReframeSettings = Field(default_factory=ReframeSettings)
    style_instruction: str = Field(default_factory=default_style_instruction, min_length=1)

    @field_validator("style_instruction")
    @classmethod
    def _not_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("style_instruction must not be blank")
        return value

    @model_validator(mode="after")
    def _reframe_target_passes(self) -> JobConfig:
        """A reframed image must pass the fill and margin checks it is reframed for."""
        target, checks = self.reframe.target_fill, self.checks
        if not checks.fill_min <= target <= checks.fill_max:
            raise ValueError(
                f"reframe.target_fill {target} must be within checks.fill_min..fill_max "
                f"({checks.fill_min}..{checks.fill_max})"
            )
        if target > 1 - 2 * checks.margin_min:
            raise ValueError(
                f"reframe.target_fill {target} leaves less than checks.margin_min on each side"
            )
        return self

    def reference_for(self, row: PromptRow) -> Path:
        """The row's own reference image if it names one, else its folder's."""
        if not row.reference:
            return self.references[row.folder]
        if self.reference_dir is None:
            raise ValueError(f"row {row.no} names a reference, but reference_dir is not set")
        return self.reference_dir / row.reference

    @property
    def slug(self) -> str:
        """The name as used in run folder names: lowercase, spaces as dashes."""
        return "-".join(self.name.lower().split())
