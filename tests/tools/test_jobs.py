"""Loading job.yaml."""

from __future__ import annotations

from pathlib import Path

import pytest

from shotwright.tools import JobConfigError, dump_job, load_job


def test_relative_paths_resolve_against_the_job_folder(make_job, monkeypatch, tmp_path) -> None:
    job_file = make_job()
    monkeypatch.chdir(tmp_path.parent)  # a different working directory must not matter
    job = load_job(job_file)
    assert job.csv == (job_file.parent / "prompts.csv").resolve()
    assert job.references["products"] == (job_file.parent / "ref-products.jpg").resolve()


def test_home_and_absolute_paths(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    job_file = tmp_path / "job.yaml"
    job_file.write_text(
        f"name: j\ncsv: ~/data/p.csv\nreferences:\n  products: {tmp_path}/r.jpg\n",
        encoding="utf-8",
    )
    job = load_job(job_file)
    assert job.csv == tmp_path / "data" / "p.csv"
    assert job.references["products"] == tmp_path / "r.jpg"


def test_every_invalid_field_is_listed(tmp_path: Path) -> None:
    job_file = tmp_path / "job.yaml"
    job_file.write_text(
        "name: j\ncsv: p.csv\nreferences: {}\nimage: {size: 10x20}\ncolour: red\n",
        encoding="utf-8",
    )
    with pytest.raises(JobConfigError) as info:
        load_job(job_file)
    message = str(info.value)
    for field in ("references", "image.size", "colour"):
        assert field in message


@pytest.mark.parametrize("text", ["- a\n- b\n", "name: [unclosed\n"])
def test_malformed_yaml(tmp_path: Path, text: str) -> None:
    (tmp_path / "job.yaml").write_text(text, encoding="utf-8")
    with pytest.raises(JobConfigError):
        load_job(tmp_path / "job.yaml")


def test_missing_file(tmp_path: Path) -> None:
    with pytest.raises(JobConfigError, match="not found"):
        load_job(tmp_path / "nope.yaml")


def test_dump_and_reload_round_trip(make_job, tmp_path: Path) -> None:
    job = load_job(make_job(extra_yaml="generation:\n  max_cost_usd: 2.5\n"))
    out = tmp_path / "copy" / "job.yaml"
    out.parent.mkdir()
    dump_job(job, out, base=job.csv.parent)
    text = out.read_text(encoding="utf-8")
    assert "csv: prompts.csv" in text  # relative inside the base folder
    (out.parent / "prompts.csv").write_bytes(job.csv.read_bytes())
    again = load_job(out)
    assert again.generation.max_cost_usd == 2.5
    assert again.style_instruction == job.style_instruction
