"""Safe output paths: no escapes, overwrite policies, run folders, atomic writes."""

from __future__ import annotations

import os
from datetime import datetime
from pathlib import Path

import pytest

from shotwright.tools import (
    OutputPathError,
    OverwriteDecisionNeeded,
    atomic_write,
    check_output_root,
    find_conflicts,
    keep_both_path,
    new_run_dir,
    plan_write,
    prepare_output_root,
    safe_target,
)


@pytest.fixture
def root(tmp_path: Path) -> Path:
    out = tmp_path / "out"
    out.mkdir()
    return out.resolve()


# ---- escapes ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("folder", "file_name"),
    [
        ("..", "a.jpg"),
        ("products", "../a.jpg"),
        ("products", "..\\a.jpg"),
        ("../../etc", "a.jpg"),
        ("/etc", "a.jpg"),
        ("products", "/etc/a.jpg"),
        ("products/../..", "a.jpg"),
        ("products", "sub/a.jpg"),
        ("products", "a..jpg"),
        (".", "a.jpg"),
    ],
)
def test_path_escapes_are_refused(root: Path, folder: str, file_name: str) -> None:
    with pytest.raises(OutputPathError):
        safe_target(root, folder, file_name)


def test_symlinked_folder_pointing_outside_is_refused(root: Path, tmp_path: Path) -> None:
    outside = tmp_path / "elsewhere"
    outside.mkdir()
    (root / "products").symlink_to(outside, target_is_directory=True)
    with pytest.raises(OutputPathError, match="outside"):
        safe_target(root, "products", "a.jpg")
    with pytest.raises(OutputPathError, match="outside"):
        atomic_write(root / "products" / "a.jpg", b"x", root=root)
    assert not (outside / "a.jpg").exists()


def test_symlinked_file_pointing_outside_is_refused(root: Path, tmp_path: Path) -> None:
    secret = tmp_path / "secret.jpg"
    secret.write_bytes(b"keep")
    (root / "products").mkdir()
    (root / "products" / "a.jpg").symlink_to(secret)
    with pytest.raises(OutputPathError):
        plan_write(root, "products", "a.jpg", "overwrite")
    assert secret.read_bytes() == b"keep"


def test_safe_target_inside_root(root: Path) -> None:
    assert safe_target(root, "products", "a.jpg") == root / "products" / "a.jpg"


def test_atomic_write_refuses_outside_root(root: Path, tmp_path: Path) -> None:
    with pytest.raises(OutputPathError):
        atomic_write(tmp_path / "x.jpg", b"x", root=root)
    with pytest.raises(OutputPathError):
        atomic_write(root / ".." / "x.jpg", b"x", root=root)
    assert not (tmp_path / "x.jpg").exists()
    with pytest.raises(OutputPathError):
        atomic_write(tmp_path / "made" / "x.jpg", b"x", root=root)
    assert not (tmp_path / "made").exists()  # refused before creating any folder outside


# ---- overwrite policy -----------------------------------------------------------------


def _existing(root: Path) -> Path:
    path = root / "products" / "a.jpg"
    path.parent.mkdir()
    path.write_bytes(b"old")
    return path


def test_new_file_is_written_under_any_policy(root: Path) -> None:
    for policy in ("ask", "skip", "overwrite", "keep_both"):
        plan = plan_write(root, "products", "a.jpg", policy)
        assert (plan.action, plan.existed) == ("write", False)


def test_ask_requires_a_decision(root: Path) -> None:
    path = _existing(root)
    with pytest.raises(OverwriteDecisionNeeded) as info:
        plan_write(root, "products", "a.jpg", "ask")
    assert info.value.path == path


def test_skip_overwrite_and_keep_both(root: Path) -> None:
    path = _existing(root)
    assert plan_write(root, "products", "a.jpg", "skip").action == "skip"
    plan = plan_write(root, "products", "a.jpg", "overwrite")
    assert (plan.action, plan.path, plan.existed) == ("write", path, True)
    assert plan_write(root, "products", "a.jpg", "keep_both").path.name == "a-2.jpg"
    (root / "products" / "a-2.jpg").write_bytes(b"")
    assert keep_both_path(path).name == "a-3.jpg"
    assert path.read_bytes() == b"old"  # planning never writes


def test_find_conflicts(root: Path) -> None:
    path = _existing(root)
    assert find_conflicts(root, [("products", "a.jpg"), ("products", "b.jpg")]) == [path]


# ---- output root and run folders --------------------------------------------------------


def test_check_output_root_has_no_side_effects(tmp_path: Path) -> None:
    target = tmp_path / "new" / "deeper"
    assert check_output_root(target) == target.resolve()
    assert not target.exists()


def test_prepare_output_root_creates_and_probes(tmp_path: Path) -> None:
    target = prepare_output_root(tmp_path / "new")
    assert target.is_dir() and list(target.iterdir()) == []


def test_home_is_expanded(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    assert check_output_root("~/catalog") == (tmp_path / "catalog").resolve()


def test_file_as_output_root_is_refused(tmp_path: Path) -> None:
    (tmp_path / "f").write_text("x")
    with pytest.raises(OutputPathError, match="not a folder"):
        check_output_root(tmp_path / "f")


@pytest.mark.skipif(os.geteuid() == 0, reason="root ignores permissions")
def test_read_only_root_is_refused(tmp_path: Path) -> None:
    locked = tmp_path / "locked"
    locked.mkdir()
    locked.chmod(0o500)
    try:
        with pytest.raises(OutputPathError, match="not writable"):
            check_output_root(locked / "sub")
        with pytest.raises(OutputPathError, match="not writable"):
            prepare_output_root(locked)
    finally:
        locked.chmod(0o700)


def test_run_folders_never_collide(root: Path) -> None:
    now = datetime(2026, 12, 4, 9, 30, 5)
    first = new_run_dir(root, "grocery-sample", now)
    second = new_run_dir(root, "grocery-sample", now)
    assert first.name == "20261204-093005-grocery-sample"
    assert second.name == "20261204-093005-grocery-sample-2"


def test_atomic_write_replaces_and_leaves_no_temp_files(root: Path) -> None:
    path = root / "products" / "a.jpg"
    atomic_write(path, b"one", root=root)
    atomic_write(path, b"two", root=root)
    assert path.read_bytes() == b"two"
    assert [p.name for p in path.parent.iterdir()] == ["a.jpg"]
