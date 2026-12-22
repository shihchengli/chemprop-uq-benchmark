"""A reader of Excel workbooks (.xlsx) that needs nothing but the standard library.

It reads what the supplementary tables of papers hold: sheets of text and numbers. Cell values come back as the
text they are stored as (a number as the digits of the file, a gap as an empty string); formulas, styles and dates
are not interpreted.
"""

import re
import zipfile
from pathlib import Path
from xml.etree import ElementTree as ET

MAIN = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
RELATIONSHIPS = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}"


def column_index(reference: str) -> int:
    """Return the zero-based column of a cell reference such as ``AB12``."""
    index = 0
    for letter in re.match(r"[A-Z]+", reference).group():
        index = index * 26 + ord(letter) - ord("A") + 1
    return index - 1


def text_of(element: ET.Element) -> str:
    return "".join(node.text or "" for node in element.iter(f"{MAIN}t"))


def read_xlsx(path: Path) -> dict[str, list[list[str]]]:
    """Return every sheet of a workbook as rows of strings, in the order of the workbook."""
    with zipfile.ZipFile(path) as archive:
        strings = []
        if "xl/sharedStrings.xml" in archive.namelist():
            strings = [text_of(item) for item in ET.fromstring(archive.read("xl/sharedStrings.xml")).findall(f"{MAIN}si")]
        targets = {rel.get("Id"): rel.get("Target") for rel in ET.fromstring(archive.read("xl/_rels/workbook.xml.rels"))}
        sheets = {}
        for sheet in ET.fromstring(archive.read("xl/workbook.xml")).find(f"{MAIN}sheets"):
            target = targets[sheet.get(f"{RELATIONSHIPS}id")].lstrip("/")
            rows = []
            for row in ET.fromstring(archive.read(target if target.startswith("xl/") else f"xl/{target}")).iter(f"{MAIN}row"):
                cells = {}
                for cell in row.findall(f"{MAIN}c"):
                    value = cell.find(f"{MAIN}v")
                    if cell.get("t") == "s" and value is not None:
                        text = strings[int(value.text)]
                    elif cell.get("t") == "inlineStr":
                        text = text_of(cell)
                    else:
                        text = value.text if value is not None and value.text is not None else ""
                    cells[column_index(cell.get("r"))] = text
                rows.append([cells.get(index, "") for index in range(max(cells) + 1)] if cells else [])
            sheets[sheet.get("name")] = rows
        return sheets
