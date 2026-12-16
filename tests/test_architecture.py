"""Enforce ShotwrightAI's layering and its use of mg-agentkit's public API only.

Layers, top to bottom (imports only flow downward):

    interfaces -> orchestrator / evals -> agents -> llm / tools -> schemas / config / observability

Packages on the same rank may not import each other, except the foundation rank
(schemas, config, observability), whose modules may use one another. Imports of
`agentkit` subpackages count at the layer they serve, so tools can't reach models.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parents[1] / "src" / "shotwright"

LAYER = {
    "schemas": 0,
    "config": 0,
    "observability": 0,
    "prompts": 0,
    "llm": 1,
    "tools": 1,
    "agents": 2,
    "orchestrator": 3,
    "evals": 3,
    "interfaces": 4,
}
FOUNDATION = 0

# Each public agentkit package, and the ShotwrightAI layer it is equivalent to.
AGENTKIT_LAYER = {
    "agentkit": 0,  # top-level package: version only
    "agentkit.config": 0,
    "agentkit.observability": 0,
    "agentkit.llm": 1,
    "agentkit.tools": 1,
    "agentkit.agents": 2,
}
# Root modules of the package and the layer each sits at.
ROOT_MODULES = {"__init__.py": 0, "__main__.py": LAYER["interfaces"] + 1}


def _imports(path: Path) -> set[str]:
    found: set[str] = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            found |= {alias.name for alias in node.names}
        elif isinstance(node, ast.ImportFrom):
            assert node.level == 0, f"{path}: use absolute imports"
            if node.module:
                found.add(node.module)
    return found


def _package(path: Path) -> str:
    return path.relative_to(SRC).parts[0].removesuffix(".py")


def _layer_of(path: Path) -> int:
    rel = path.relative_to(SRC)
    if len(rel.parts) == 1:
        return ROOT_MODULES[rel.name]
    return LAYER[rel.parts[0]]


def _sources() -> list[Path]:
    return sorted(SRC.rglob("*.py"))


def test_every_package_has_a_layer() -> None:
    packages = {p.name for p in SRC.iterdir() if p.is_dir() and p.name != "__pycache__"}
    assert packages == set(LAYER)
    roots = {p.name for p in SRC.glob("*.py")}
    assert roots == set(ROOT_MODULES)


def test_imports_only_flow_downward() -> None:
    bad = []
    for path in _sources():
        src_pkg, src_layer = _package(path), _layer_of(path)
        for module in _imports(path):
            parts = module.split(".")
            if parts[0] != "shotwright" or len(parts) < 2 or parts[1] == src_pkg:
                continue
            target = LAYER[parts[1]]
            same_foundation = target == src_layer == FOUNDATION
            if target >= src_layer and not same_foundation:
                bad.append(f"{path.relative_to(SRC)} imports {module}")
    assert bad == []


def test_agentkit_imports_are_public_and_respect_layers() -> None:
    bad = []
    for path in _sources():
        src_layer = _layer_of(path)
        for module in _imports(path):
            if module.split(".")[0] != "agentkit":
                continue
            if module not in AGENTKIT_LAYER:
                # e.g. agentkit.llm.router or agentkit.testing: internals, or test-only.
                bad.append(f"{path.relative_to(SRC)} imports non-public {module}")
            elif AGENTKIT_LAYER[module] > src_layer:
                bad.append(f"{path.relative_to(SRC)} imports {module} (above its layer)")
    assert bad == []


def test_tools_never_reach_models() -> None:
    bad = [
        f"{path.relative_to(SRC)} imports {module}"
        for path in (SRC / "tools").rglob("*.py")
        for module in _imports(path)
        if module.startswith(("agentkit.llm", "agentkit.agents", "shotwright.llm", "openai"))
        or module.startswith("anthropic")
    ]
    assert bad == []


def test_agents_do_not_import_each_other() -> None:
    bad = []
    for path in (SRC / "agents").glob("*.py"):
        for module in _imports(path):
            parts = module.split(".")
            sibling = parts[:2] == ["shotwright", "agents"] and len(parts) > 2
            if sibling and parts[2] not in ("base", path.stem):
                bad.append(f"agents/{path.name} imports {module}")
    assert bad == []


@pytest.mark.parametrize("path", _sources(), ids=lambda p: str(p.relative_to(SRC)))
def test_modules_stay_small(path: Path) -> None:
    assert len(path.read_text(encoding="utf-8").splitlines()) <= 300
