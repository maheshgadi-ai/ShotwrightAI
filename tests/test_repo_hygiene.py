"""Repository hygiene: `.gitignore` never hides required files, and no build-tool traces."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

# Files and folders the project needs in version control.
REQUIRED = [
    "pyproject.toml",
    "README.md",
    "LICENSE",
    ".env.example",
    ".gitignore",
    ".github/workflows/ci.yml",
    "docs/decisions.md",
    "docs/architecture.md",
    "docs/evaluation.md",
    "docs/images/review-grid.png",
    "src/shotwright/config/profiles/budget.yaml",
    "src/shotwright/config/profiles/default.yaml",
    "src/shotwright/config/profiles/generator.yaml",
    "src/shotwright/prompts/inspector.md",
    "examples/grocery-sample/job.yaml",
    "examples/grocery-sample/image-prompts.csv",
    "examples/grocery-sample/reference-products.jpg",
    "examples/grocery-sample/sample-run/manifest.csv",
    "examples/grocery-sample/sample-run/products/apples.jpg",
    "evals/results/report.md",
    "tests/conftest.py",
]
# Local-only files that must stay out.
IGNORED = [
    ".env",
    ".env.local",
    ".venv/bin/python",
    "outputs/20260101-000000-sample/products/apples.jpg",
    "src/shotwright/__pycache__/cli.cpython-311.pyc",
    ".pytest_cache/v/cache/lastfailed",
]

# Assembled from parts so this file does not contain the strings it looks for.
FORBIDDEN = [
    "Claude" + " Code",
    "CLAUDE" + ".md",
    "." + "claude/",
    "." + "agents/",
    "Co-Authored" + "-By",
    "Generated" + " with",
    "ai" + "suite",
    "mile" + "stone",
    "k" + "kd",
]
SKIP_DIRS = {".git", ".venv", "venv", "__pycache__", ".pytest_cache", ".ruff_cache", "outputs"}
SKIP_FILES = {"CLAUDE" + ".md"}
TEXT_SUFFIXES = {".py", ".md", ".toml", ".yaml", ".yml", ".txt", ".csv", ".cfg", ".ini", ""}


def _ignored(paths: list[str], tmp_path: Path) -> set[str]:
    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    shutil.copy(ROOT / ".gitignore", repo / ".gitignore")
    for rel in paths:
        target = repo / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.touch()
    result = subprocess.run(
        ["git", "-C", str(repo), "check-ignore", "--stdin"],
        input="\n".join(paths),
        capture_output=True,
        text=True,
        check=False,
    )
    return set(result.stdout.split())


@pytest.mark.skipif(shutil.which("git") is None, reason="git is not installed")
def test_gitignore_keeps_required_files(tmp_path: Path) -> None:
    assert _ignored(REQUIRED, tmp_path) == set()


@pytest.mark.skipif(shutil.which("git") is None, reason="git is not installed")
def test_gitignore_hides_local_files(tmp_path: Path) -> None:
    assert _ignored(IGNORED, tmp_path) == set(IGNORED)


def _text_files() -> list[Path]:
    files = []
    for path in ROOT.rglob("*"):
        rel = path.relative_to(ROOT)
        if any(part in SKIP_DIRS or part.startswith("." + "claude") for part in rel.parts):
            continue
        if path.is_file() and path.name not in SKIP_FILES and path.suffix in TEXT_SUFFIXES:
            files.append(path)
    return files


def test_no_build_tool_traces() -> None:
    hits = [
        f"{path.relative_to(ROOT)}: {word!r}"
        for path in _text_files()
        for word in FORBIDDEN
        if word.lower() in path.read_text(encoding="utf-8", errors="ignore").lower()
    ]
    assert hits == []
