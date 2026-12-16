"""Reading the prompt CSV."""

from __future__ import annotations

from pathlib import Path

from shotwright.schemas import ColumnMap
from shotwright.tools import read_prompt_csv, select_rows


def _read(tmp_path: Path, text: str | bytes, columns: ColumnMap | None = None):
    path = tmp_path / "p.csv"
    path.write_bytes(text if isinstance(text, bytes) else text.encode("utf-8"))
    return read_prompt_csv(path, columns)


def test_reads_rows_and_keeps_every_column(tmp_path: Path) -> None:
    parsed, issues = _read(tmp_path, "no,folder,file_name,prompt,notes\n1,p,a.jpg,Apples,hi\n")
    assert issues == []
    assert parsed.fieldnames == ["no", "folder", "file_name", "prompt", "notes"]
    assert parsed.rows[0].target == "p/a.jpg"
    assert parsed.raw_rows[0]["notes"] == "hi"
    assert len(parsed.sha256) == 64


def test_prompt_is_kept_exactly(tmp_path: Path) -> None:
    prompt = '  Crème fraîche, "fresh" — 70%,\nsecond line  '
    quoted = '"' + prompt.replace('"', '""') + '"'
    parsed, issues = _read(tmp_path, f"no,folder,file_name,prompt\n1,p,a.jpg,{quoted}\n")
    assert issues == []
    assert parsed.rows[0].prompt == prompt


def test_utf8_bom_is_accepted(tmp_path: Path) -> None:
    parsed, issues = _read(tmp_path, b"\xef\xbb\xbfno,folder,file_name,prompt\n1,p,a.jpg,x\n")
    assert issues == [] and parsed.fieldnames[0] == "no"


def test_crlf_line_endings(tmp_path: Path) -> None:
    parsed, _ = _read(tmp_path, "no,folder,file_name,prompt\r\n1,p,a.jpg,x\r\n2,p,b.jpg,y\r\n")
    assert [r.no for r in parsed.rows] == [1, 2]


def test_column_mapping(tmp_path: Path) -> None:
    columns = ColumnMap(no="#", folder="Folder", file_name="File", prompt="Image prompt")
    parsed, issues = _read(tmp_path, "#,Folder,File,Image prompt\n7,p,a.jpg,x\n", columns)
    assert issues == [] and parsed.rows[0].no == 7


def test_missing_columns_reported(tmp_path: Path) -> None:
    parsed, issues = _read(tmp_path, "no,folder,prompt\n1,p,x\n")
    assert parsed is None
    assert [i.code for i in issues] == ["csv_columns"]
    assert "file_name" in issues[0].message


def test_row_problems_are_all_reported(tmp_path: Path) -> None:
    text = (
        "no,folder,file_name,prompt,done\n"
        "one,p,a.jpg,x,\n"  # line 2: no isn't an integer
        "2,p,b.jpg\n"  # line 3: too few fields
        "\n"  # blank line: ignored
        "3,p,c.jpg,z,maybe\n"  # line 5: unknown done value (warning)
    )
    parsed, issues = _read(tmp_path, text)
    assert [(i.code, i.line, i.severity) for i in issues] == [
        ("bad_no", 2, "error"),
        ("csv_fields", 3, "error"),
        ("done_value", 5, "warning"),
    ]
    assert [r.no for r in parsed.rows] == [3]


def test_duplicate_header_and_encoding(tmp_path: Path) -> None:
    _, issues = _read(tmp_path, "no,no,folder,file_name,prompt\n")
    assert [i.code for i in issues] == ["csv_header"]
    _, issues = _read(tmp_path, "no,folder,file_name,prompt\n1,p,a.jpg,caf\xe9\n".encode("latin-1"))
    assert [i.code for i in issues] == ["csv_encoding"]
    _, issues = _read(tmp_path, b"")
    assert [i.code for i in issues] == ["csv_empty"]


def test_done_values(tmp_path: Path) -> None:
    rows = "".join(f"{n},p,{n}.jpg,x,{v}\n" for n, v in enumerate(["yes", "X", "1", "", "no"], 1))
    parsed, _ = _read(tmp_path, "no,folder,file_name,prompt,done\n" + rows)
    assert [r.done for r in parsed.rows] == [True, True, True, False, False]


def test_select_rows(tmp_path: Path) -> None:
    rows = "".join(f"{n},p,{n}.jpg,x,{'yes' if n == 3 else ''}\n" for n in (5, 1, 3, 4, 2))
    parsed, _ = _read(tmp_path, "no,folder,file_name,prompt,done\n" + rows)
    assert [r.no for r in select_rows(parsed.rows)] == [1, 2, 4, 5]
    assert [r.no for r in select_rows(parsed.rows, from_no=2, to_no=4)] == [2, 4]
    assert [r.no for r in select_rows(parsed.rows, include_done=True)] == [1, 2, 3, 4, 5]
