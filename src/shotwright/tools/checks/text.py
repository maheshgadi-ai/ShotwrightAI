"""Text check: local, offline OCR, in two levels.

OCR runs on RapidOCR (ONNX Runtime) with the detection and recognition models that ship
inside the package, so nothing is downloaded and no image leaves the machine.

Two passes: the whole image, then the subject's crop enlarged, which finds small, curved
and angled print that the detector misses at full-frame resolution.

Produce texture (pear speckles, walnut ridges, seeds, spices) sometimes reads as short
text. Measured on real text-free photos, those hits are weak: lower confidence, and boxes
that are slivers a few pixels across or as big as a whole fruit. So an image fails only on
strong evidence: high confidence, enough letters or digits, and a box shaped like a line of
print. Weaker hits are *suspects*: the image passes the code check, and the inspector must
confirm or reject each one before the image can pass.
"""

from __future__ import annotations

import io
import logging
import threading
from dataclasses import dataclass
from typing import Any, ClassVar, Literal, Protocol

import numpy as np
from PIL import Image

from shotwright.schemas import CheckResult, CheckSettings, TextSuspect
from shotwright.tools.checks.subject import Subject

logger = logging.getLogger(__name__)

Point = tuple[float, float]


@dataclass(frozen=True)
class TextHit:
    """One OCR hit. `box` is the detector's quadrilateral (clockwise from top-left) in the
    pixels of the image it was found in; None when the detector gives no box."""

    text: str
    confidence: float
    box: tuple[Point, Point, Point, Point] | None = None

    @property
    def alnum(self) -> int:
        """Letters and digits in the hit; symbols such as '●' don't count as text."""
        return sum(ch.isalnum() for ch in self.text)

    @property
    def only_round_glyphs(self) -> bool:
        """Made only of round glyphs ("00", "9O"): what two round items side by side read as."""
        chars = [ch for ch in self.text if ch.isalnum()]
        return bool(chars) and all(ch in ROUND_GLYPHS for ch in chars)

    def shape(self) -> tuple[float, float, float] | None:
        """(width, height, skew) of the box; skew is 0 for a rectangle and grows as opposite
        sides differ in length. None without a box."""
        if self.box is None:
            return None
        b = np.asarray(self.box, dtype=float)
        top, right, bottom, left = (float(np.linalg.norm(b[(i + 1) % 4] - b[i])) for i in range(4))
        skew = abs(top - bottom) / max(top, bottom, 1e-9) + abs(left - right) / max(
            left, right, 1e-9
        )
        return (top + bottom) / 2, (left + right) / 2, skew

    def mapped(self, offset: Point, factor: float) -> TextHit:
        """This hit with its box moved from an enlarged crop back into the full image."""
        if self.box is None:
            return self
        (dx, dy) = offset
        box = tuple((x / factor + dx, y / factor + dy) for x, y in self.box)
        return TextHit(self.text, self.confidence, box)  # type: ignore[arg-type]


# Glyphs OCR reads into round fruit and vegetables. A hit made only of these isn't text;
# real print ("500g", "A1") always has another character.
ROUND_GLYPHS = frozenset("0OoQDCc689")


class TextDetector(Protocol):
    def detect(self, pixels: np.ndarray) -> list[TextHit]:
        """Every piece of text found in an RGB array."""
        ...


class RapidOcrDetector:
    """RapidOCR with its bundled models, loaded on first use and shared between threads."""

    # Report candidates well below any sensible threshold; the check applies its own.
    # A lower box threshold than RapidOCR's default (0.5) keeps short codes such as "A1".
    _PARAMS: ClassVar[dict[str, Any]] = {
        "Global.log_level": "error",
        "Global.text_score": 0.3,
        "Det.box_thresh": 0.3,
    }

    def __init__(self) -> None:
        self._engine: Any = None
        self._lock = threading.Lock()

    def _load(self) -> Any:
        from rapidocr import RapidOCR  # slow import: only when OCR is first needed

        logging.getLogger("RapidOCR").setLevel(logging.ERROR)
        return RapidOCR(params=dict(self._PARAMS))

    def detect(self, pixels: np.ndarray) -> list[TextHit]:
        with self._lock:
            if self._engine is None:
                self._engine = self._load()
            result = self._engine(np.ascontiguousarray(pixels[..., ::-1]))  # RGB -> BGR
        texts = result.txts or ()
        scores = result.scores or ()
        boxes = result.boxes if result.boxes is not None else [None] * len(texts)
        return [
            TextHit(str(t), float(s), _box(b))
            for t, s, b in zip(texts, scores, boxes, strict=False)
        ]


def _box(raw: Any) -> tuple[Point, Point, Point, Point] | None:
    if raw is None:
        return None
    points = [(float(x), float(y)) for x, y in np.asarray(raw).reshape(4, 2)]
    return points[0], points[1], points[2], points[3]


_default: RapidOcrDetector | None = None
_default_lock = threading.Lock()


def default_detector() -> RapidOcrDetector:
    """The process-wide OCR detector (the models load once)."""
    global _default
    with _default_lock:
        if _default is None:
            _default = RapidOcrDetector()
        return _default


def subject_crop(
    pixels: np.ndarray, subject: Subject, side: int
) -> tuple[np.ndarray, Point, float] | None:
    """The subject's bounding box (plus a small pad), enlarged so its longer side is `side`,
    with the crop's top-left corner in the image and the enlargement factor.

    None when there is no subject or the crop wouldn't be larger than it is in the frame.
    """
    if subject.bbox is None or side <= 0:
        return None
    top, left, bottom, right = subject.bbox
    height, width = pixels.shape[:2]
    pad = round(0.015 * max(height, width))
    y0, x0 = max(0, top - pad), max(0, left - pad)
    crop = pixels[y0 : bottom + pad, x0 : right + pad]
    factor = side / max(crop.shape[:2])
    if factor <= 1.05:
        return None
    size = (round(crop.shape[1] * factor), round(crop.shape[0] * factor))
    enlarged = np.asarray(Image.fromarray(crop).resize(size, Image.Resampling.LANCZOS))
    return enlarged, (float(x0), float(y0)), factor


Level = Literal["fail", "suspect"]


def looks_like_a_line(hit: TextHit, settings: CheckSettings) -> bool:
    """A box shaped like a line of print, in the pixels it was found in. A hit without a
    box can't be ruled out on shape."""
    shape = hit.shape()
    if shape is None:
        return True
    width, height, skew = shape
    per_char = width / max(height, 1e-9) / max(hit.alnum, 1)
    return (
        min(width, height) >= settings.ocr_line_min_px
        and skew <= settings.ocr_line_max_skew
        and settings.ocr_line_char_width_min <= per_char <= settings.ocr_line_char_width_max
    )


def text_level(hit: TextHit, settings: CheckSettings) -> Level | None:
    """`fail` on strong evidence, `suspect` on weaker evidence, None if it isn't text."""
    if hit.only_round_glyphs:
        return None
    if (
        hit.confidence >= settings.ocr_fail_confidence
        and hit.alnum >= settings.ocr_fail_chars
        and looks_like_a_line(hit, settings)
    ):
        return "fail"
    if (
        hit.confidence >= settings.ocr_suspect_confidence
        and hit.alnum >= settings.ocr_suspect_chars
    ):
        return "suspect"
    return None


def counts_as_text(hit: TextHit, settings: CheckSettings) -> bool:
    """Strong enough to fail an image on its own."""
    return text_level(hit, settings) == "fail"


def find_text(
    pixels: np.ndarray, detector: TextDetector, settings: CheckSettings, subject: Subject | None
) -> list[tuple[TextHit, Level | None]]:
    """Every hit from both passes with its level, judged in the pixels it was found in (a
    box's size means something only there); boxes are then given in the full image."""
    found = [(hit, text_level(hit, settings)) for hit in detector.detect(pixels)]
    zoom = subject_crop(pixels, subject, settings.ocr_zoom_side) if subject else None
    if zoom is not None:
        crop, offset, factor = zoom
        found += [
            (hit.mapped(offset, factor), text_level(hit, settings)) for hit in detector.detect(crop)
        ]
    return found


def _bounds(hit: TextHit) -> tuple[int, int, int, int]:
    if hit.box is None:
        return (0, 0, 0, 0)
    xs, ys = [p[0] for p in hit.box], [p[1] for p in hit.box]
    return round(min(xs)), round(min(ys)), round(max(xs)), round(max(ys))


def check_text(
    pixels: np.ndarray,
    detector: TextDetector,
    settings: CheckSettings,
    subject: Subject | None = None,
) -> CheckResult:
    """Fail on strong text; pass with suspects for the inspector on weak text; else pass."""
    judged = find_text(pixels, detector, settings, subject)
    strong = [hit for hit, level in judged if level == "fail"]
    if strong:
        shown = ", ".join(f"{h.text!r} ({h.confidence:.2f})" for h in strong[:3])
        more = f" and {len(strong) - 3} more" if len(strong) > 3 else ""
        return CheckResult(name="text", passed=False, detail=f"text found: {shown}{more}")
    weak = sorted(
        (hit for hit, level in judged if level == "suspect"), key=lambda h: -h.confidence
    )[: settings.ocr_max_suspects]
    if not weak:
        return CheckResult(name="text", passed=True, detail="no text found")
    suspects = [
        TextSuspect(id=i, text=h.text, confidence=round(h.confidence, 3), box=_bounds(h))
        for i, h in enumerate(weak, 1)
    ]
    shown = ", ".join(f"{h.text!r} ({h.confidence:.2f})" for h in weak[:3])
    return CheckResult(
        name="text",
        passed=True,
        detail=f"no strong text; {len(weak)} weak hit(s) for the inspector: {shown}",
        suspects=suspects,
    )


def closeup(image: Image.Image, box: tuple[int, int, int, int], side: int = 448) -> bytes:
    """A PNG close-up of a suspect region with some surroundings, enlarged to `side` pixels
    on its longer side, so the inspector can see what OCR read."""
    left, top, right, bottom = box
    pad = max(24, round(1.5 * max(bottom - top, 1)))
    cx, cy = (left + right) / 2, (top + bottom) / 2
    half = max(48, (right - left) / 2 + pad, (bottom - top) / 2 + pad)
    region = (
        max(0, round(cx - half)),
        max(0, round(cy - half)),
        min(image.width, round(cx + half)),
        min(image.height, round(cy + half)),
    )
    crop = image.convert("RGB").crop(region)
    factor = side / max(crop.size)
    crop = crop.resize(
        (max(1, round(crop.width * factor)), max(1, round(crop.height * factor))),
        Image.Resampling.LANCZOS,
    )
    out = io.BytesIO()
    crop.save(out, "PNG")
    return out.getvalue()
