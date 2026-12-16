"""`shotwright eval ...` end to end: free commands, and billed ones on stub models."""

from __future__ import annotations

import json
import shutil
from collections.abc import Iterator
from pathlib import Path

import pytest
from typer.testing import CliRunner

from eval_fakes import StubProvider, stub_models
from fakes import NoText, StubGenerator, StubInspector, stub_components
from shotwright.config import Settings, get_settings
from shotwright.interfaces import eval_billed_cli
from shotwright.interfaces.cli import app
from shotwright.orchestrator.batch import BatchRunner
from shotwright.orchestrator.session import create_run
from shotwright.tools import checks as checks_module
from shotwright.tools import load_job, read_prompt_csv, select_rows

runner = CliRunner()
ROOT = Path(__file__).resolve().parents[2]
CSV = (
    "no,folder,file_name,prompt\n"
    '1,products,apples.png,"Three red apples on a pure white background."\n'
    '2,products,pears.png,"Two pears on a pure white background."\n'
)


@pytest.fixture(autouse=True)
def offline(monkeypatch: pytest.MonkeyPatch) -> Iterator[StubProvider]:
    """No keys, no OCR model, and stub models wherever an evaluation would bill."""
    monkeypatch.setenv("OPENAI_API_KEY", "")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "")
    get_settings.cache_clear()
    monkeypatch.setattr(checks_module, "default_detector", NoText)
    provider = StubProvider()
    monkeypatch.setattr(
        eval_billed_cli, "build_eval_models", lambda *a: stub_models(provider=provider)
    )
    yield provider
    get_settings.cache_clear()


def test_plan_prints_every_estimate_and_bills_nothing(tmp_path) -> None:
    job = ROOT / "examples/grocery-sample/job.yaml"
    result = runner.invoke(app, ["eval", "plan", "--job", str(job), "--runs-root", str(tmp_path)])
    assert result.exit_code == 0, result.output
    out = result.output
    assert out.count("Checker accuracy: the inspector") == 2  # both profiles
    assert "judge: consistency" in out and "images, none arm" in out
    assert "Batch run of grocery-sample (12 rows)" in out
    assert out.rstrip().endswith("Nothing was billed.")


def test_checks_writes_a_report(tmp_path) -> None:
    set_dir, results = tmp_path / "set", tmp_path / "results"
    assert runner.invoke(app, ["eval", "defects", str(set_dir), "--count", "1"]).exit_code == 0
    result = runner.invoke(app, ["eval", "checks", str(set_dir), "--results-dir", str(results)])
    assert result.exit_code == 0, result.output
    (report,) = results.glob("*-checker-accuracy-set.md")
    assert "| `margin` |" in report.read_text() and "### Per defect type" in report.read_text()


def test_the_inspector_refuses_a_synthetic_set(tmp_path) -> None:
    set_dir = tmp_path / "set"
    runner.invoke(app, ["eval", "defects", str(set_dir), "--count", "1"])
    result = runner.invoke(app, ["eval", "inspector", str(set_dir), "--yes"])
    assert result.exit_code == 2 and "no source run" in result.output


def reference(make_job, tmp_path: Path, *extra: str, input: str | None = None):
    job = make_job(CSV, references={"products": "ref.png"})
    args = ["eval", "reference", str(job), "--out", str(tmp_path / "cmp")]
    args += ["--results-dir", str(tmp_path / "results"), "--runs-root", str(tmp_path / "none")]
    return runner.invoke(app, [*args, *extra], input=input)


def test_reference_asks_first_and_saying_no_bills_nothing(make_job, tmp_path, offline) -> None:
    result = reference(make_job, tmp_path, input="n\n")
    assert result.exit_code == 1
    assert "images, image arm" in result.output and "Start? This is billed" in result.output
    assert offline.calls == [] and not (tmp_path / "cmp").exists()  # nothing written either
    assert reference(make_job, tmp_path, "--arms", "image,none", input="n\n").exit_code == 1


def test_reference_end_to_end_then_the_report_counts_labels(make_job, tmp_path, offline) -> None:
    result = reference(make_job, tmp_path, "--yes")
    assert result.exit_code == 0, result.output
    assert len(offline.calls) == 6  # 2 rows x 3 arms
    assert "## Pairwise style judgements" in result.output
    labels = tmp_path / "cmp/leak-labels.csv"
    lines = labels.read_text().splitlines()
    assert len(lines) == 7 and lines[1].endswith(",")  # blank `leaked` for a person to fill
    labels.write_text("\n".join([lines[0]] + [line + "no" for line in lines[1:]]) + "\n")
    again = runner.invoke(
        app,
        ["eval", "reference-report", str(tmp_path / "cmp"), "--results-dir", str(tmp_path / "r2")],
    )
    assert again.exit_code == 0, again.output
    assert "0 of 2" in again.output  # leaks labelled per arm
    rerun = reference(make_job, tmp_path, "--yes")
    assert rerun.exit_code == 0 and len(offline.calls) == 6  # nothing left to make


def test_reference_refuses_a_folder_with_other_settings(make_job, tmp_path) -> None:
    assert reference(make_job, tmp_path, "--yes").exit_code == 0
    other = reference(make_job, tmp_path, "--yes", "--arms", "image,none")
    assert other.exit_code == 2 and "other settings" in other.output


def test_reference_needs_two_known_arms(make_job, tmp_path) -> None:
    result = reference(make_job, tmp_path, "--yes", "--arms", "image,sketch")
    assert result.exit_code == 2 and "two or more" in result.output


def test_batch_reports_a_finished_run(make_job, tmp_path) -> None:
    job = load_job(make_job(CSV, references={"products": "ref.png"}))
    parsed, _ = read_prompt_csv(job.csv, job.columns)
    store = create_run(
        job, parsed, select_rows(parsed.rows), output_root=tmp_path / "runs",
        profile="budget", settings=Settings(_env_file=None),
    )  # fmt: skip
    BatchRunner(store, stub_components(StubGenerator(), StubInspector()),
                cache_dir=tmp_path / "cards").run()  # fmt: skip
    results = tmp_path / "results"
    result = runner.invoke(
        app, ["eval", "batch", str(store.run_dir), "--results-dir", str(results)]
    )
    assert result.exit_code == 0, result.output
    assert "| First-try pass rate | 100% (0 after reframing) |" in result.output
    assert len(list(results.glob("*-batch.md"))) == 1


def test_no_generated_report_contains_an_absolute_home_path(
    make_job, tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))  # the job, runs and sets all live under "home"
    example = Path("examples/grocery-sample")  # `eval inspector` prices against this job
    shutil.copytree(ROOT / example, tmp_path / example)
    results = tmp_path / "results"
    to_results = ["--results-dir", str(results)]

    def invoke(*args: str) -> None:
        result = runner.invoke(app, ["eval", *args])
        assert result.exit_code == 0, result.output

    def assert_clean(reports: int) -> None:
        files = list(results.iterdir())
        assert len(files) == 2 * reports  # Markdown and JSON
        for file in files:
            assert str(tmp_path) not in file.read_text(), file.name
            file.unlink()

    job = load_job(make_job(CSV, references={"products": "ref.png"}))
    parsed, _ = read_prompt_csv(job.csv, job.columns)
    store = create_run(
        job, parsed, select_rows(parsed.rows), output_root=tmp_path / "runs",
        profile="budget", settings=Settings(_env_file=None),
    )  # fmt: skip
    BatchRunner(store, stub_components(StubGenerator(), StubInspector()),
                cache_dir=tmp_path / "cards").run()  # fmt: skip

    invoke("batch", str(store.run_dir), *to_results)
    assert_clean(reports=1)
    set_dir = str(tmp_path / "set")
    invoke("defects", set_dir, "--run", str(store.run_dir), "--rows", "1")
    invoke("checks", set_dir, *to_results)
    assert_clean(reports=1)
    invoke("inspector", set_dir, "--yes", "--runs-root", str(tmp_path / "none"), *to_results)
    assert_clean(reports=1)
    assert reference(make_job, tmp_path, "--yes").exit_code == 0
    assert_clean(reports=1)

    # An evaluation started by an older version saved the absolute path in eval.json.
    meta_path = tmp_path / "cmp" / "eval.json"
    meta = json.loads(meta_path.read_text())
    meta_path.write_text(json.dumps({**meta, "job": str(tmp_path / "job" / "job.yaml")}))
    invoke("reference-report", str(tmp_path / "cmp"), *to_results)
    assert_clean(reports=1)
    resumed = reference(make_job, tmp_path, "--yes")
    assert resumed.exit_code == 0, resumed.output
    assert_clean(reports=1)
