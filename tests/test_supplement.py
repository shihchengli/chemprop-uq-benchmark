import zipfile
from xml.sax.saxutils import escape

import pandas as pd
import pytest
import yaml

from uqbench import cli, fetch, supplement
from uqbench.download import sha256_of
from uqbench.xlsx import read_xlsx

MAIN = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
REL = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"


def column_letter(index):
    return "ABCDEFGHIJ"[index]


def write_workbook(path, sheets):
    """Write a minimal .xlsx: ``sheets`` is {name: rows}; a str cell is a shared string, a float cell a number,
    None a missing cell (the cell is left out, as Excel does)."""
    strings = []
    sheet_xml = []
    for rows in sheets.values():
        body = []
        for number, row in enumerate(rows, start=1):
            cells = []
            for index, value in enumerate(row):
                ref = f"{column_letter(index)}{number}"
                if value is None:
                    continue
                if isinstance(value, str):
                    strings.append(value)
                    cells.append(f'<c r="{ref}" t="s"><v>{len(strings) - 1}</v></c>')
                else:
                    cells.append(f'<c r="{ref}"><v>{value!r}</v></c>')
            body.append(f'<row r="{number}">{"".join(cells)}</row>')
        sheet_xml.append(f'<worksheet xmlns="{MAIN}"><sheetData>{"".join(body)}</sheetData></worksheet>')
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("xl/sharedStrings.xml", f'<sst xmlns="{MAIN}">' + "".join(f"<si><t>{escape(s)}</t></si>" for s in strings) + "</sst>")
        z.writestr(
            "xl/workbook.xml",
            f'<workbook xmlns="{MAIN}" xmlns:r="{REL}"><sheets>'
            + "".join(f'<sheet name="{name}" sheetId="{i}" r:id="rId{i}"/>' for i, name in enumerate(sheets, start=1))
            + "</sheets></workbook>",
        )
        z.writestr(
            "xl/_rels/workbook.xml.rels",
            '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            + "".join(f'<Relationship Id="rId{i}" Target="worksheets/sheet{i}.xml"/>' for i in range(1, len(sheets) + 1))
            + "</Relationships>",
        )
        for i, xml in enumerate(sheet_xml, start=1):
            z.writestr(f"xl/worksheets/sheet{i}.xml", xml)


def test_a_workbook_is_read_with_text_numbers_and_gaps(tmp_path):
    write_workbook(tmp_path / "w.xlsx", {"A": [["title"], ["x", "y", "z"], ["a & b", 0.5, None, "tail"]], "B": [["only", 3.0]]})
    sheets = read_xlsx(tmp_path / "w.xlsx")
    assert list(sheets) == ["A", "B"]
    assert sheets["A"][1] == ["x", "y", "z"]
    assert sheets["A"][2] == ["a & b", "0.5", "", "tail"]  # a missing cell is an empty string
    assert sheets["B"] == [["only", "3.0"]]


SHEET = [
    ["Table S1. Related to Figure 2"],
    ["id", "smiles", "value", "other"],
    ["a", "CCO", 0.25, "x"],
    ["b", "CCN", None, "y"],
    ["c", "CCC", 0.5, "z"],
]
SPEC = {"source": "workbook", "sheet": "S", "header": 2}


def test_the_rows_of_a_sheet_are_rebuilt_by_the_columns_of_the_file(tmp_path):
    write_workbook(tmp_path / "w.xlsx", {"S": SHEET})
    frame = supplement.rebuild(read_xlsx(tmp_path / "w.xlsx"), SPEC, ["smiles", "id", "value"])
    assert list(frame.columns) == ["smiles", "id", "value"]
    assert frame["id"].tolist() == ["a", "b", "c"]
    assert frame["value"].tolist() == ["0.25", "", "0.5"]


def test_rows_without_a_value_in_the_named_column_can_be_left_out(tmp_path):
    write_workbook(tmp_path / "w.xlsx", {"S": SHEET})
    frame = supplement.rebuild(read_xlsx(tmp_path / "w.xlsx"), SPEC | {"keep_filled": "value"}, ["id", "value"])
    assert frame["id"].tolist() == ["a", "c"]


def test_a_column_that_the_sheet_does_not_have_is_named(tmp_path):
    write_workbook(tmp_path / "w.xlsx", {"S": SHEET})
    with pytest.raises(ValueError, match="nothing"):
        supplement.rebuild(read_xlsx(tmp_path / "w.xlsx"), SPEC, ["id", "nothing"])


def committed(**changes):
    frame = pd.DataFrame({"id": ["a", "c"], "smiles": ["CCO", "CCC"], "value": ["0.25", "0.5"]})
    for column, values in changes.items():
        frame[column] = values
    return frame


def rebuilt():
    return pd.DataFrame({"id": ["a", "c"], "smiles": ["CCO", "CCC"], "value": ["0.25", "0.5000000000001"]})


def test_files_that_agree_have_no_discrepancy_and_numbers_agree_within_their_tolerance():
    assert supplement.discrepancies(rebuilt(), committed(), {"value": 1e-9}) == []


def test_a_number_beyond_its_tolerance_is_reported_with_its_row_and_column():
    found = supplement.discrepancies(rebuilt(), committed(value=["0.25", "0.51"]), {"value": 1e-9})
    assert len(found) == 1 and "row 2" in found[0] and "value" in found[0] and "0.51" in found[0]


def test_a_column_without_a_tolerance_is_compared_as_text():
    found = supplement.discrepancies(rebuilt(), committed(smiles=["CCO", "OCC"]), {})
    assert len(found) == 2  # row 2 differs in the structure, and in the text of the value, which has no tolerance here
    assert any("smiles" in line and "OCC" in line for line in found)
    assert any("value" in line for line in found)


def test_a_different_number_of_rows_is_reported():
    found = supplement.discrepancies(rebuilt(), committed().iloc[:1], {"value": 1e-9})
    assert found == ["2 rows in the supplement, 1 in the file"]


def test_a_blank_and_a_number_differ():
    found = supplement.discrepancies(rebuilt(), committed(value=["", "0.5"]), {"value": 1e-9})
    assert len(found) == 1 and "row 1" in found[0]


def make_root(tmp_path, committed_frame, place_workbook=True):
    """A repository with a source file that claims to be a sheet of a workbook that is placed by hand."""
    tmp_path.mkdir(parents=True, exist_ok=True)
    (tmp_path / "config").mkdir()
    (tmp_path / "data" / "raw").mkdir(parents=True)
    write_workbook(tmp_path / "workbook.xlsx", {"S": SHEET})
    if place_workbook:
        (tmp_path / "workbook.xlsx").replace(tmp_path / "data" / "raw" / "workbook.xlsx")
        workbook = tmp_path / "data" / "raw" / "workbook.xlsx"
    else:
        workbook = tmp_path / "workbook.xlsx"
    committed_frame.to_csv(tmp_path / "data" / "file.csv", index=False)
    sources = {
        "file": {"path": "data/file.csv", "sha256": sha256_of(tmp_path / "data" / "file.csv"), "supplement": SPEC | {"keep_filled": "value", "numbers": {"value": 1e-9}}},
        "workbook": {"filename": "workbook.xlsx", "sha256": sha256_of(workbook), "manual": "Download workbook.xlsx from the publisher."},
    }
    (tmp_path / "config" / "datasets.yaml").write_text(yaml.safe_dump({"sources": sources, "datasets": {}}))
    return tmp_path


def test_verify_stokes_returns_zero_when_the_file_is_what_the_workbook_says(tmp_path, capsys):
    root = make_root(tmp_path, committed())
    assert supplement.verify_stokes(root) == 0
    assert "file: 2 rows match workbook" in capsys.readouterr().out


def test_verify_stokes_returns_one_and_lists_the_differences(tmp_path, capsys):
    root = make_root(tmp_path, committed(smiles=["CCO", "CCCC"]))
    assert supplement.verify_stokes(root) == 1
    assert "CCCC" in capsys.readouterr().out


def test_a_workbook_that_is_not_in_place_is_asked_for_by_name(tmp_path):
    root = make_root(tmp_path, committed(), place_workbook=False)
    with pytest.raises(FileNotFoundError, match="Download workbook.xlsx"):
        supplement.verify_stokes(root)


def test_fetching_a_source_by_hand_that_is_missing_says_what_to_do_but_fetching_all_goes_on(tmp_path, capsys):
    root = make_root(tmp_path, committed(), place_workbook=False)
    with pytest.raises(FileNotFoundError, match="Download workbook.xlsx"):
        fetch.fetch_all(root, ["workbook"])
    fetch.fetch_all(root)  # every source: the missing workbook is reported, the others are still verified
    out = capsys.readouterr().out
    assert "file: verified" in out and "workbook: not in place" in out


def test_fetching_all_still_stops_at_a_missing_file_that_is_kept_in_the_repository(tmp_path):
    root = make_root(tmp_path, committed())
    (root / "data" / "file.csv").unlink()
    with pytest.raises(FileNotFoundError, match="file.csv"):
        fetch.fetch_all(root)


def test_a_sheet_that_the_workbook_does_not_have_is_named_with_the_ones_it_has(tmp_path):
    write_workbook(tmp_path / "w.xlsx", {"S": SHEET, "T": SHEET})
    with pytest.raises(ValueError, match="no sheet 'X'.*S, T"):
        supplement.rebuild(read_xlsx(tmp_path / "w.xlsx"), SPEC | {"sheet": "X"}, ["id"])


def test_a_header_row_beyond_the_sheet_is_reported(tmp_path):
    write_workbook(tmp_path / "w.xlsx", {"S": SHEET})
    with pytest.raises(ValueError, match="header"):
        supplement.rebuild(read_xlsx(tmp_path / "w.xlsx"), SPEC | {"header": 20}, ["id"])


def test_a_column_name_that_the_sheet_repeats_is_reported(tmp_path):
    write_workbook(tmp_path / "w.xlsx", {"S": [["title"], ["id", "id", "value"], ["a", "b", 1.0]]})
    with pytest.raises(ValueError, match="twice"):
        supplement.rebuild(read_xlsx(tmp_path / "w.xlsx"), SPEC, ["id", "value"])


def test_the_column_that_selects_rows_need_not_be_a_column_of_the_file(tmp_path):
    write_workbook(tmp_path / "w.xlsx", {"S": SHEET})
    frame = supplement.rebuild(read_xlsx(tmp_path / "w.xlsx"), SPEC | {"keep_filled": "value"}, ["id", "smiles"])
    assert frame["id"].tolist() == ["a", "c"] and list(frame.columns) == ["id", "smiles"]


def test_the_same_text_is_the_same_value_whatever_it_is_and_only_numbers_are_close():
    assert supplement.same_number("n/a", "n/a", 1e-9)  # the same text on both sides
    assert not supplement.same_number("1_0", "10", 1e-9)  # not a number: text only
    assert not supplement.same_number(" 0.5", "0.5", 1e-9)
    assert supplement.same_number("1.64E-05", "1.6448862879769799E-5", {"absolute": 1e-9, "relative": 5e-3})  # rounded to 3 digits
    assert supplement.same_number("6.5e-11", "0", {"absolute": 1e-9, "relative": 5e-3})
    assert not supplement.same_number("1e-8", "0", {"absolute": 1e-9, "relative": 5e-3})
    assert not supplement.same_number("0.100", "0.101", {"absolute": 1e-9, "relative": 5e-3})


def test_verify_stokes_is_a_command_whose_exit_status_says_whether_the_files_match(tmp_path):
    root = make_root(tmp_path / "same", committed())
    with pytest.raises(SystemExit) as same:
        cli.main(["--root", str(root), "verify-stokes"])
    assert same.value.code == 0
    root = make_root(tmp_path / "other", committed(smiles=["CCO", "CCCC"]))
    with pytest.raises(SystemExit) as other:
        cli.main(["--root", str(root), "verify-stokes"])
    assert other.value.code == 1


def test_a_workbook_with_another_content_is_reported_and_the_other_sources_are_still_fetched(tmp_path, capsys):
    root = make_root(tmp_path, committed())
    (root / "data" / "raw" / "workbook.xlsx").write_bytes(b"<html>an error page</html>")  # not what the checksum pins
    with pytest.raises(Exception, match="workbook.xlsx"):  # asked for by name: it stops at once
        fetch.fetch_all(root, ["workbook"])
    with pytest.raises(Exception, match="workbook"):  # all of them: the others are verified first, and it stops at the end
        fetch.fetch_all(root)
    out = capsys.readouterr().out
    assert "file: verified" in out and "workbook: has another checksum" in out


def test_empty_rows_of_a_sheet_are_not_rows_of_the_data(tmp_path):
    write_workbook(tmp_path / "w.xlsx", {"S": [["title"], ["id", "value"], ["a", 1.0], [], ["b", 2.0], [None, None]]})
    frame = supplement.rebuild(read_xlsx(tmp_path / "w.xlsx"), SPEC, ["id", "value"])
    assert frame["id"].tolist() == ["a", "b"]
