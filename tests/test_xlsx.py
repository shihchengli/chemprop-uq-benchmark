import zipfile

from uqbench.xlsx import read_xlsx

TRANSITIONAL = ("http://schemas.openxmlformats.org/spreadsheetml/2006/main", "http://schemas.openxmlformats.org/officeDocument/2006/relationships")
STRICT = ("http://purl.oclc.org/ooxml/spreadsheetml/main", "http://purl.oclc.org/ooxml/officeDocument/relationships")


def workbook(path, rows_xml, shared=None, namespaces=TRANSITIONAL, target="worksheets/sheet1.xml", name="S"):
    """Write a workbook of one sheet, from the XML of its rows and (if any) of its shared strings."""
    main, rel = namespaces
    with zipfile.ZipFile(path, "w") as z:
        if shared is not None:
            z.writestr("xl/sharedStrings.xml", f'<sst xmlns="{main}">{shared}</sst>')
        z.writestr("xl/workbook.xml", f'<workbook xmlns="{main}" xmlns:r="{rel}"><sheets><sheet name="{name}" sheetId="1" r:id="rId1"/></sheets></workbook>')
        z.writestr("xl/_rels/workbook.xml.rels", f'<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships"><Relationship Id="rId1" Target="{target}"/></Relationships>')
        z.writestr("xl/worksheets/sheet1.xml", f'<worksheet xmlns="{main}"><sheetData>{rows_xml}</sheetData></worksheet>')
    return path


def read(tmp_path, rows_xml, **kwargs):
    return read_xlsx(workbook(tmp_path / "w.xlsx", rows_xml, **kwargs))["S"]


def test_inline_strings_and_numbers_are_read_without_shared_strings(tmp_path):
    rows = read(tmp_path, '<row r="1"><c r="A1" t="inlineStr"><is><t>hello</t></is></c><c r="B1"><v>2.5</v></c></row>')
    assert rows == [["hello", "2.5"]]


def test_the_runs_of_a_rich_text_string_are_joined_and_phonetic_runs_are_left_out(tmp_path):
    shared = "<si><r><t>Hel</t></r><r><rPr/><t>lo</t></r></si><si><t>Tokyo</t><rPh sb=\"0\" eb=\"2\"><t>TOKYO</t></rPh></si>"
    rows = read(tmp_path, '<row r="1"><c r="A1" t="s"><v>0</v></c><c r="B1" t="s"><v>1</v></c></row>', shared=shared)
    assert rows == [["Hello", "Tokyo"]]


def test_an_escaped_character_is_decoded(tmp_path):
    rows = read(tmp_path, '<row r="1"><c r="A1" t="s"><v>0</v></c></row>', shared="<si><t>a_x000D_b</t></si>")
    assert rows == [["a\rb"]]


def test_rows_that_are_missing_from_the_file_are_empty_rows_of_the_sheet(tmp_path):
    rows = read(tmp_path, '<row r="1"><c r="A1"><v>1</v></c></row><row r="4"><c r="A4"><v>4</v></c></row>')
    assert rows == [["1"], [], [], ["4"]]  # the n-th row of the list is the row n of the sheet


def test_cells_without_a_reference_follow_each_other(tmp_path):
    rows = read(tmp_path, '<row r="1"><c t="s"><v>0</v></c><c t="s"><v>1</v></c></row>', shared="<si><t>x</t></si><si><t>y</t></si>")
    assert rows == [["x", "y"]]


def test_a_workbook_in_the_strict_namespace_is_read(tmp_path):
    rows = read(tmp_path, '<row r="1"><c r="A1" t="s"><v>0</v></c></row>', shared="<si><t>strict</t></si>", namespaces=STRICT)
    assert rows == [["strict"]]


def test_an_absolute_path_to_a_sheet_is_followed(tmp_path):
    rows = read(tmp_path, '<row r="1"><c r="A1"><v>7</v></c></row>', target="/xl/worksheets/sheet1.xml")
    assert rows == [["7"]]


def test_a_gap_inside_a_row_is_an_empty_string(tmp_path):
    rows = read(tmp_path, '<row r="1"><c r="A1"><v>1</v></c><c r="C1"><v>3</v></c></row>')
    assert rows == [["1", "", "3"]]
