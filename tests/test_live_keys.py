"""API keys reach live-marked tests only: a pytest run in a subprocess, with fake keys set
before the conftest is imported, uses this repository's real conftest."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FAKE = {"OPENAI_API_KEY": "sk-fake-openai", "ANTHROPIC_API_KEY": "sk-ant-fake"}

INNER = """
import os

import pytest

def test_normal_test_gets_no_keys():
    assert "OPENAI_API_KEY" not in os.environ
    assert "ANTHROPIC_API_KEY" not in os.environ

@pytest.mark.live
def test_live_test_gets_the_captured_keys():
    assert os.environ["OPENAI_API_KEY"] == "sk-fake-openai"
    assert os.environ["ANTHROPIC_API_KEY"] == "sk-ant-fake"
"""


def run_inner(tmp_path: Path, env: dict[str, str]) -> subprocess.CompletedProcess[str]:
    (tmp_path / "conftest.py").write_text((ROOT / "tests" / "conftest.py").read_text("utf-8"))
    (tmp_path / "test_inner.py").write_text(INNER)
    (tmp_path / "pytest.ini").write_text("[pytest]\nmarkers =\n    live: billed\n")
    return subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "-rs", str(tmp_path)],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )


def test_only_live_tests_get_the_keys(tmp_path: Path) -> None:
    result = run_inner(tmp_path, {**os.environ, **FAKE})
    assert result.returncode == 0, result.stdout + result.stderr
    assert "2 passed" in result.stdout


def test_live_tests_skip_without_keys(tmp_path: Path) -> None:
    env = {k: v for k, v in os.environ.items() if k not in FAKE}
    result = run_inner(tmp_path, env)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "1 passed, 1 skipped" in result.stdout
    assert "live test needs ANTHROPIC_API_KEY, OPENAI_API_KEY" in result.stdout


def test_this_test_has_no_keys() -> None:
    for name in FAKE:
        assert name not in os.environ
