"""Rules for CSV `folder` and `file_name` values, which become one path component each."""

from __future__ import annotations

import re
from pathlib import PurePath

from shotwright.schemas import EXTENSION_FORMATS

ALLOWED_EXTENSIONS = tuple(EXTENSION_FORMATS)
_CONTROL = re.compile(r"[\x00-\x1f\x7f]")
_MAX_BYTES = 255  # the usual file-name limit on macOS, Linux and Windows


def component_problems(value: str) -> list[str]:
    """Why `value` is unsafe as a single file or folder name (empty when it is safe)."""
    if value == "":
        return ["is empty"]
    found = []
    if value != value.strip():
        found.append("has leading or trailing spaces")
    if "/" in value or "\\" in value:
        found.append("contains a path separator")
    if ".." in value:
        found.append("contains '..'")
    if value.startswith("."):
        found.append("starts with '.' (a hidden file)")
    if _CONTROL.search(value):
        found.append("contains control characters")
    if len(value.encode("utf-8")) > _MAX_BYTES:
        found.append(f"is longer than {_MAX_BYTES} bytes")
    return found


def folder_problems(value: str) -> list[str]:
    """Why `value` is not a safe output folder name."""
    return component_problems(value)


def file_name_problems(value: str) -> list[str]:
    """Why `value` is not a safe image file name with an allowed extension."""
    found = component_problems(value)
    if value and not found:
        suffix = PurePath(value).suffix.lower()
        if suffix not in ALLOWED_EXTENSIONS:
            found.append(f"must end in one of {', '.join(ALLOWED_EXTENSIONS)}")
        elif not PurePath(value).stem:
            found.append("has no name before the extension")
    return found


def extension_format(file_name: str) -> str | None:
    """The image format a file name's extension names (`jpeg`, `png`, `webp`), if any."""
    return EXTENSION_FORMATS.get(PurePath(file_name).suffix.lower())
