"""`run`, `resume`, `status`, `review` and `export`, end to end on stub models."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest
from typer.testing import CliRunner

from fakes import StubGenerator, stub_components
from shotwright.config import get_settings
from shotwright.interfaces.cli import app
from shotwright.interfaces.run_cli import parse_nos
from shotwright.orchestrator import session
from shotwright.tools import RunStore
from shotwright.tools.run_lock import RunLock

runner = CliRunner()


@pytest.fixture(autouse=True)
def stub_models(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    get_settings.cache_clear()
    monkeypatch.setattr(session, "build_components", lambda *a: stub_components())
    yield
    get_settings.cache_clear()


def start(make_job, tmp_path: Path, *extra: str, input: str | None = None):
    out = tmp_path / "out"
    result = runner.invoke(app, ["run", str(make_job()), "--output", str(out), *extra], input=input)
    runs = (
        [p for p in out.iterdir() if p.is_dir() and not p.name.startswith(".")]
        if out.exists()
        else []
    )
    return result, runs


def test_run_shows_the_estimate_then_processes_rows_in_order(make_job, tmp_path) -> None:
    result, (run_dir,) = start(make_job, tmp_path, "--yes")
    assert result.exit_code == 0, result.output
    out = result.output
    assert "rows:       2 (no 1 to 2); cap $10.00" in out
    assert "max cost:   use --max-cost" in out
    assert out.index("1 — products/apples.jpg") < out.index("2 — products/bananas.jpg")
    assert "completed: 2 needs_review" in out
    assert (run_dir / "run.log").is_file()


def test_run_asks_before_billing_and_creates_nothing_on_no(make_job, tmp_path) -> None:
    result, runs = start(make_job, tmp_path, input="n\n")
    assert result.exit_code == 1
    assert "Start? Image generation and inspection are billed" in result.output
    assert runs == []


def test_run_refuses_an_invalid_job_before_billing(make_job, tmp_path) -> None:
    job = make_job("no,folder,file_name,prompt\n1,products,a.jpg,\n")
    result = runner.invoke(app, ["run", str(job), "--output", str(tmp_path / "o"), "--yes"])
    assert result.exit_code == 1
    assert "[empty_prompt]" in result.output and "Nothing was billed" in result.output


def test_review_then_export(make_job, tmp_path) -> None:
    _, (run_dir,) = start(make_job, tmp_path, "--yes")
    listed = runner.invoke(app, ["review", str(run_dir)])
    assert "needs review: 1 — products/apples.jpg" in listed.output
    approved = runner.invoke(app, ["review", str(run_dir), "--approve", "1", "--skip", "2"])
    assert approved.exit_code == 0, approved.output
    assert "1 — approved" in approved.output and "2 — skipped" in approved.output
    exported = runner.invoke(app, ["export", str(run_dir)])
    assert exported.exit_code == 0, exported.output
    assert "exported 1 image(s)" in exported.output
    assert (run_dir / "products/apples.jpg").is_file()
    again = runner.invoke(app, ["export", str(run_dir)], input="keep-both\n")
    assert "1 file(s) already exist" in again.output, again.output
    assert again.exit_code == 0, again.output
    assert (run_dir / "products/apples-2.jpg").is_file()
    status = runner.invoke(app, ["status", str(run_dir)])
    assert "2 — SKIPPED (skipped in review)" in status.output


def test_review_refuses_rows_not_awaiting_review(make_job, tmp_path) -> None:
    _, (run_dir,) = start(make_job, tmp_path, "--yes")
    runner.invoke(app, ["review", str(run_dir), "--approve", "1"])
    again = runner.invoke(app, ["review", str(run_dir), "--approve", "1"])
    assert again.exit_code == 2
    assert "not available for this action: [1]" in again.output


def test_regenerate_from_review_then_resume(make_job, tmp_path, monkeypatch) -> None:
    _, (run_dir,) = start(make_job, tmp_path, "--yes")
    gen = StubGenerator()
    monkeypatch.setattr(session, "build_components", lambda *a: stub_components(generator=gen))
    runner.invoke(app, ["review", str(run_dir), "--regenerate", "2"])
    resumed = runner.invoke(app, ["resume", str(run_dir), "--yes"])
    assert resumed.exit_code == 0, resumed.output
    assert len(gen.calls) == 1
    assert len(RunStore.load(run_dir).state.row(2).attempts) == 2
    assert "Nothing to resume." in runner.invoke(app, ["resume", str(run_dir)]).output


def test_a_run_in_use_is_refused(make_job, tmp_path) -> None:
    _, (run_dir,) = start(make_job, tmp_path, "--yes")
    runner.invoke(app, ["review", str(run_dir), "--regenerate", "1"])
    with RunLock(run_dir):
        for args in (
            ["resume", str(run_dir), "--yes"],
            ["review", str(run_dir), "--approve", "2"],
            ["export", str(run_dir)],
        ):
            result = runner.invoke(app, args)
            assert result.exit_code == 2, args
            assert "is in use by pid" in result.output


def test_unfinished_run_exits_3_with_how_to_continue(make_job, tmp_path, monkeypatch) -> None:
    from agentkit.llm import BudgetExceeded

    gen = StubGenerator(fail={1: BudgetExceeded("cap")})
    monkeypatch.setattr(session, "build_components", lambda *a: stub_components(generator=gen))
    result, (run_dir,) = start(make_job, tmp_path, "--yes")
    assert result.exit_code == 3
    assert f"Continue with: shotwright resume {run_dir}" in result.output


def test_parse_nos() -> None:
    assert parse_nos("1,3-5", [1, 2, 3, 4, 5]) == [1, 3, 4, 5]
    assert parse_nos("all", [2, 7]) == [2, 7]
    assert parse_nos(None, [1]) == []
