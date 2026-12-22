"""A reader of Excel workbooks (.xlsx) that needs nothing but the standard library.

It reads what the supplementary tables of papers hold: sheets of text and numbers. Cell values come back as the
text they are stored as (a number as the digits of the file, a gap as an empty string); formulas, styles and dates
are not interpreted. A sheet is a list of rows in which the n-th row of the list is the row n of the sheet (rows
that the file leaves out are empty lists). Workbooks in either of the two XML namespaces of the format are read.
"""

import re
import zipfile
from pathlib import Path
from xml.etree import ElementTree as ET

ESCAPE = re.compile(r"_x([0-9A-Fa-f]{4})_")


def local(tag: str) -> str:
    """The name of an XML tag without its namespace."""
    return tag.rsplit("}", 1)[-1]


def children(element: ET.Element, name: str) -> list[ET.Element]:
    return [child for child in element if local(child.tag) == name]


def column_index(reference: str) -> int:
    """Return the zero-based column of a cell reference such as ``AB12``."""
    index = 0
    for letter in re.match(r"[A-Z]+", reference).group():
        index = index * 26 + ord(letter) - ord("A") + 1
    return index - 1


def text_of(element: ET.Element) -> str:
    """The text of a string item: its text and that of its runs, but not the phonetic runs (the readings)."""
    parts = []
    for child in element:
        if local(child.tag) == "t":
            parts.append(child.text or "")
        elif local(child.tag) == "r":
            parts += [node.text or "" for node in children(child, "t")]
    return ESCAPE.sub(lambda match: chr(int(match.group(1), 16)), "".join(parts))


def sheet_part(target: str) -> str:
    """The path of a sheet in the archive from its target in the relationships."""
    target = target.lstrip("/")
    return target if target.startswith("xl/") else f"xl/{target}"


def read_rows(xml: bytes, strings: list[str]) -> list[list[str]]:
    rows: list[list[str]] = []
    number = 0
    for row in ET.fromstring(xml).iter():
        if local(row.tag) != "row":
            continue
        number = int(row.get("r")) if row.get("r") else number + 1
        cells, position = {}, -1
        for cell in children(row, "c"):
            position = column_index(cell.get("r")) if cell.get("r") else position + 1
            value = next(iter(children(cell, "v")), None)
            if cell.get("t") == "s" and value is not None:
                text = strings[int(value.text)]
            elif cell.get("t") == "inlineStr":
                text = "".join(text_of(item) for item in children(cell, "is"))
            else:
                text = value.text if value is not None and value.text is not None else ""
            cells[position] = text
        rows += [[] for _ in range(number - 1 - len(rows))]  # the rows that the file leaves out
        rows.append([cells.get(index, "") for index in range(max(cells) + 1)] if cells else [])
    return rows


def read_xlsx(path: Path) -> dict[str, list[list[str]]]:
    """Return every sheet of a workbook as rows of strings, in the order of the workbook."""
    with zipfile.ZipFile(path) as archive:
        strings = []
        if "xl/sharedStrings.xml" in archive.namelist():
            strings = [text_of(item) for item in children(ET.fromstring(archive.read("xl/sharedStrings.xml")), "si")]
        targets = {rel.get("Id"): rel.get("Target") for rel in ET.fromstring(archive.read("xl/_rels/workbook.xml.rels"))}
        sheets = {}
        for sheet in next(iter(children(ET.fromstring(archive.read("xl/workbook.xml")), "sheets"))):
            identifier = next(value for key, value in sheet.attrib.items() if local(key) == "id" and "relationships" in key)
            sheets[sheet.get("name")] = read_rows(archive.read(sheet_part(targets[identifier])), strings)
        return sheets
