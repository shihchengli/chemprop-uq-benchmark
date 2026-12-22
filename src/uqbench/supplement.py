"""Check data files kept in the repository against the supplementary tables they were taken from."""

from pathlib import Path

import pandas as pd

from .config import load_config, source_path
from .fetch import fetch_source
from .xlsx import read_xlsx

SHOWN = 20  # differences printed for a file


def rebuild(sheets: dict[str, list[list[str]]], spec: dict, columns: list[str]) -> pd.DataFrame:
    """Return the ``columns`` of one sheet, as text, in the order of the sheet.

    ``spec`` names the sheet (``sheet``) and the row of the column names (``header``, counted from 1). With
    ``keep_filled``, only the rows with a value in that column are kept. Rows that are empty are dropped.
    """
    rows = sheets[spec["sheet"]]
    names = list(rows[spec["header"] - 1])
    for column in columns:
        if column not in names:
            raise ValueError(f"sheet {spec['sheet']} has no column '{column}' (it has: {', '.join(n for n in names if n)})")
    positions = [names.index(column) for column in columns]
    body = [[(row + [""] * len(names))[position] for position in positions] for row in rows[spec["header"]:] if any(row)]
    frame = pd.DataFrame(body, columns=columns, dtype=str)
    if "keep_filled" in spec:
        frame = frame[frame[spec["keep_filled"]] != ""].reset_index(drop=True)
    return frame


def same_number(left: str, right: str, tolerance: float) -> bool:
    """Whether two cells hold numbers that differ by no more than ``tolerance`` (or are both empty)."""
    if left == "" or right == "":
        return left == right
    try:
        return abs(float(left) - float(right)) <= tolerance
    except ValueError:
        return False


def discrepancies(rebuilt: pd.DataFrame, file: pd.DataFrame, numbers: dict[str, float]) -> list[str]:
    """Return a line for each way the rows of the file differ from those rebuilt from the supplement.

    The rows are compared in order. A column in ``numbers`` is compared as a number, with that tolerance; any other
    column as text.
    """
    if len(rebuilt) != len(file):
        return [f"{len(rebuilt)} rows in the supplement, {len(file)} in the file"]
    found = []
    for column in rebuilt.columns:
        for row, (new, old) in enumerate(zip(rebuilt[column], file[column]), start=1):
            equal = same_number(new, old, numbers[column]) if column in numbers else new == old
            if not equal:
                found.append(f"row {row}, {column}: {new!r} in the supplement, {old!r} in the file")
    return found


def verify_stokes(root: Path) -> int:
    """Check every source that names a supplementary table against it. Return 0 if all match, 1 otherwise."""
    sources = load_config(root)["sources"]
    status = 0
    for name, source in sources.items():
        if "supplement" not in source:
            continue
        spec = source["supplement"]
        fetch_source(root, sources[spec["source"]])  # the workbook, placed by hand: stops here if it is not in place
        file = pd.read_csv(source_path(root, source), encoding="utf-8-sig", dtype=str, keep_default_na=False)
        rebuilt = rebuild(read_xlsx(source_path(root, sources[spec["source"]])), spec, list(file.columns))
        found = discrepancies(rebuilt, file, spec.get("numbers", {}))
        if found:
            print(f"{name}: {len(found)} differences from {spec['source']}, sheet {spec['sheet']}")
            for line in found[:SHOWN]:
                print(f"  {line}")
            status = 1
        else:
            print(f"{name}: {len(file)} rows match {spec['source']}, sheet {spec['sheet']}")
    return status
