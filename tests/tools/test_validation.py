"""Job validation: every rule, all problems at once, nothing billed."""

from __future__ import annotations

from pathlib import Path

import pytest

from shotwright.tools import load_job, validate_job

ROOT = Path(__file__).resolve().parents[2]
HEADER = "no,folder,file_name,prompt\n"


def _codes(report) -> list[str]:
    return [i.code for i in report.issues]


def test_good_job_is_valid(make_job) -> None:
    report, parsed = validate_job(load_job(make_job()))
    assert report.ok, report.issues
    assert report.row_count == 3 and report.done_count == 1
    assert report.rows_per_folder == {"products": 2, "categories": 1}
    assert parsed is not None


def test_every_problem_reported_at_once(make_job) -> None:
    csv = HEADER + (
        "1,products,a.jpg,Apples\n"
        "1,products,b.jpg,Bananas\n"  # duplicate no
        "2,products,A.JPG,Again\n"  # same file as a.jpg on macOS/Windows
        "3,products,../c.jpg,x\n"  # path escape
        "4,products,d.gif,x\n"  # bad extension
        "5,products,e.jpg,   \n"  # empty prompt
        "6,sides,f.jpg,x\n"  # folder without a reference
        "seven,products,g.jpg,x\n"  # bad no
    )
    report, _ = validate_job(load_job(make_job(csv)))
    codes = _codes(report)
    for code in (
        "duplicate_no",
        "duplicate_target",
        "unsafe_file_name",
        "empty_prompt",
        "missing_reference",
        "bad_no",
        "unused_reference",
    ):
        assert code in codes, code
    assert codes.count("duplicate_target") == 2
    assert not report.ok


@pytest.mark.parametrize(
    ("folder", "file_name"),
    [
        ("products", "a/b.jpg"),
        ("products", "a\\b.jpg"),
        ("products", "..jpg"),
        ("products", ".hidden.jpg"),
        ("products", "noext"),
        ("products", " a.jpg"),
        ("products", "a.jpg.exe"),
        ("..", "a.jpg"),
        ("pro/ducts", "a.jpg"),
        ("", "a.jpg"),
        ("products", ""),
    ],
)
def test_unsafe_names(make_job, folder: str, file_name: str) -> None:
    csv = HEADER + f'1,"{folder}","{file_name}",x\n'
    report, _ = validate_job(load_job(make_job(csv)))
    assert {"unsafe_folder", "unsafe_file_name"} & set(_codes(report)), report.issues


def test_reference_problems(make_job, image_writer) -> None:
    job_file = make_job(references={"products": "p.jpg", "categories": "c.jpg"})
    (job_file.parent / "c.jpg").write_bytes(b"not an image")
    image_writer(job_file.parent / "p.jpg", "GIF")
    report, _ = validate_job(load_job(job_file))
    messages = [i.message for i in report.errors if i.code == "bad_reference"]
    assert len(messages) == 2
    assert any("GIF" in m for m in messages)
    assert any("not a readable image" in m for m in messages)


def test_missing_csv_still_checks_references(make_job) -> None:
    job_file = make_job()
    (job_file.parent / "prompts.csv").unlink()
    (job_file.parent / "ref-cat.png").unlink()
    report, parsed = validate_job(load_job(job_file))
    assert parsed is None
    assert _codes(report) == ["csv_missing", "bad_reference"]


def test_fixed_output_format_must_match_extensions(make_job) -> None:
    job_file = make_job(extra_yaml="output:\n  format: jpeg\n")
    report, _ = validate_job(load_job(job_file))
    assert [i.row_no for i in report.issues if i.code == "format_mismatch"] == [3]


def test_all_done_and_empty_csv(make_job) -> None:
    report, _ = validate_job(
        load_job(make_job("no,folder,file_name,prompt,done\n1,products,a.jpg,x,yes\n"))
    )
    assert "all_done" in _codes(report)
    report, _ = validate_job(load_job(make_job(HEADER)))
    assert "csv_empty" in _codes(report)


def test_example_csv_is_valid_with_its_references(tmp_path: Path, image_writer) -> None:
    example = ROOT / "examples" / "grocery-sample"
    job = load_job(example / "job.yaml")
    refs = {k: image_writer(tmp_path / v.name) for k, v in job.references.items()}
    report, parsed = validate_job(job.model_copy(update={"references": refs}))
    assert report.ok and report.issues == []
    assert [r.no for r in parsed.rows] == list(range(1, 13))
    assert report.rows_per_folder == {"products": 8, "categories": 4}
