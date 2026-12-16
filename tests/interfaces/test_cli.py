"""The `shotwright` command line."""

from __future__ import annotations

from collections.abc import Iterator

import pytest
from typer.testing import CliRunner

from shotwright import __version__
from shotwright.config import get_settings
from shotwright.interfaces.cli import app

runner = CliRunner()


@pytest.fixture(autouse=True)
def fresh_settings() -> Iterator[None]:
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


def test_version() -> None:
    result = runner.invoke(app, ["--version"])
    assert result.exit_code == 0
    assert result.output.strip() == f"shotwright {__version__}"


def test_models_shows_every_role_for_the_budget_profile() -> None:
    result = runner.invoke(app, ["models"])
    assert result.exit_code == 0, result.output
    assert "profile: budget" in result.output
    for role in ("style_analyst", "generator", "inspector", "judge"):
        assert role in result.output
    assert "openai:gpt-image-2.6-flare (quality medium)" in result.output
    assert "inspector      anthropic:claude-sonnet-5-5 (effort medium)" in result.output


def test_models_for_the_default_profile() -> None:
    result = runner.invoke(app, ["models", "--profile", "default"])
    assert result.exit_code == 0, result.output
    assert "anthropic:claude-opus-5-5" in result.output


def test_models_reports_a_broken_rule(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MODEL__INSPECTOR", "openai:gpt-6.2-sol")
    result = runner.invoke(app, ["models"])
    assert result.exit_code == 2
    assert "different provider than the generator" in result.output


def test_unknown_profile_is_an_error() -> None:
    result = runner.invoke(app, ["models", "--profile", "premium"])
    assert result.exit_code == 2
    assert "Unknown profile" in result.output


def test_validate_a_good_job(make_job, tmp_path) -> None:
    result = runner.invoke(app, ["validate", str(make_job()), "--output", str(tmp_path / "o")])
    assert result.exit_code == 0, result.output
    assert "rows:       3 (1 already done); categories 1, products 2" in result.output
    assert "(writable)" in result.output
    assert "Valid, with 0 warning(s)." in result.output
    assert not (tmp_path / "o").exists()  # validation creates nothing


def test_validate_lists_every_problem(make_job, tmp_path) -> None:
    csv = "no,folder,file_name,prompt\n1,products,a.jpg,\n1,sides,../b.jpg,x\n"
    result = runner.invoke(app, ["validate", str(make_job(csv)), "--output", str(tmp_path)])
    assert result.exit_code == 1
    for code in ("empty_prompt", "duplicate_no", "unsafe_file_name", "missing_reference"):
        assert f"[{code}]" in result.output
    assert "Nothing was billed." in result.output


def test_validate_reports_an_unusable_output_folder(make_job, tmp_path) -> None:
    (tmp_path / "file").write_text("x")
    result = runner.invoke(app, ["validate", str(make_job()), "--output", str(tmp_path / "file")])
    assert result.exit_code == 1
    assert "ERROR [output]" in result.output


def test_validate_rejects_a_broken_job_file(tmp_path) -> None:
    (tmp_path / "job.yaml").write_text("name: x\n", encoding="utf-8")
    result = runner.invoke(app, ["validate", str(tmp_path / "job.yaml")])
    assert result.exit_code == 2
    assert "csv" in result.output and "references" in result.output


def test_check_command(tmp_path) -> None:
    from shotwright.evals import plant, render_good

    good = render_good(0)
    good.image.save(tmp_path / "good.png")
    plant(good.image, "crop", seed=0).save(tmp_path / "crop.png")
    ok = runner.invoke(app, ["check", str(tmp_path / "good.png"), "--prompt", good.prompt])
    assert ok.exit_code == 0, ok.output
    assert "pass  background" in ok.output
    bad = runner.invoke(app, ["check", str(tmp_path / "crop.png"), "--prompt", good.prompt])
    assert bad.exit_code == 1
    assert "FAIL  margin" in bad.output and "touches the" in bad.output
    na = runner.invoke(app, ["check", str(tmp_path / "good.png")])
    assert "n/a   background" in na.output


def test_check_command_uses_job_settings(make_job, tmp_path) -> None:
    from shotwright.evals import render_good

    render_good(0).image.save(tmp_path / "good.png")
    job = make_job(extra_yaml="image:\n  size: 512x512\n")
    result = runner.invoke(app, ["check", str(tmp_path / "good.png"), "--job", str(job)])
    assert result.exit_code == 1 and "expected 512x512" in result.output


def test_eval_defects_command(tmp_path) -> None:
    out = tmp_path / "set"
    result = runner.invoke(app, ["eval", "defects", str(out), "--count", "1"])
    assert result.exit_code == 0, result.output
    assert "17 images from 1 sources" in result.output
    assert len(list((out / "images").iterdir())) == 17
    again = runner.invoke(app, ["eval", "defects", str(out)])
    assert again.exit_code == 2 and "not empty" in again.output


def test_validate_shows_the_estimate_and_the_cap_a_batch_needs(make_job, tmp_path) -> None:
    result = runner.invoke(app, ["validate", str(make_job()), "--output", str(tmp_path)])
    assert result.exit_code == 0, result.output
    assert "profile budget: openai:gpt-image-2.6-flare (medium)" in result.output
    assert (
        "2 rows x 1.47 expected attempts (up to 3; reframing on); 2 reference(s)" in result.output
    )
    assert "max cost:   use --max-cost " in result.output
    assert "WARNING [cost]" not in result.output  # the job's $10 cap is enough


def test_validate_warns_when_the_cap_is_too_low(make_job, tmp_path) -> None:
    job = make_job(extra_yaml="generation:\n  max_cost_usd: 0.5\n")
    result = runner.invoke(app, ["validate", str(job), "--output", str(tmp_path)])
    assert result.exit_code == 0, result.output
    assert "WARNING [cost] the cap $0.50 is below" in result.output
    assert "about 0 of 2 rows will fit" in result.output
    assert "Valid, with 1 warning(s). Nothing was billed." in result.output
    raised = runner.invoke(
        app, ["validate", str(job), "--output", str(tmp_path), "--max-cost", "50"]
    )
    assert "WARNING [cost]" not in raised.output


def test_validate_estimates_the_default_profile(make_job, tmp_path) -> None:
    result = runner.invoke(
        app, ["validate", str(make_job()), "--output", str(tmp_path), "--profile", "default"]
    )
    assert "openai:gpt-image-2.6-sunburst (high), inspector anthropic:claude-opus-5-5" in (
        result.output
    )
