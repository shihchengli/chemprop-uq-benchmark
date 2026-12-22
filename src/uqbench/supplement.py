"""Check data files kept in the repository against the supplementary tables they were taken from."""

import re
from pathlib import Path

import pandas as pd

from .config import load_config, source_path
from .fetch import fetch_source
from .xlsx import read_xlsx

SHOWN = 20  # differences printed for a file


NUMBER = re.compile(r"[-+]?(\d+(\.\d*)?|\.\d+)([eE][-+]?\d+)?")


def rebuild(sheets: dict[str, list[list[str]]], spec: dict, columns: list[str]) -> pd.DataFrame:
    """Return the ``columns`` of one sheet, as text, in the order of the sheet.

    ``spec`` names the sheet (``sheet``) and the row of the column names (``header``, counted from 1). With
    ``keep_filled``, only the rows with a value in that column (which need not be one of ``columns``) are kept. Rows
    that are empty are dropped.
    """
    if spec["sheet"] not in sheets:
        raise ValueError(f"the workbook has no sheet '{spec['sheet']}'; its sheets are: {', '.join(sheets)}")
    rows = sheets[spec["sheet"]]
    if not 1 <= spec["header"] <= len(rows):
        raise ValueError(f"sheet {spec['sheet']} has {len(rows)} rows, so its header cannot be row {spec['header']}")
    names = list(rows[spec["header"] - 1])

    def position(column: str) -> int:
        if column not in names:
            raise ValueError(f"sheet {spec['sheet']} has no column '{column}' (it has: {', '.join(n for n in names if n)})")
        if names.count(column) > 1:
            raise ValueError(f"the column '{column}' is in sheet {spec['sheet']} twice")
        return names.index(column)

    positions = [position(column) for column in columns]
    keep = position(spec["keep_filled"]) if "keep_filled" in spec else None
    width = len(names)
    body = [
        [(row + [""] * width)[index] for index in positions]
        for row in rows[spec["header"] :]
        if any(row) and (keep is None or (row + [""] * width)[keep] != "")
    ]
    return pd.DataFrame(body, columns=columns, dtype=str)


def same_number(left: str, right: str, tolerance: float | dict) -> bool:
    """Whether two cells agree: the same text, or numbers that differ by no more than the tolerance.

    The tolerance is an absolute one (a number), or ``{absolute, relative}``: a difference may be up to ``absolute``
    plus ``relative`` times the larger value. Only text that is a plain number is read as one.
    """
    if left == right:
        return True
    if not (NUMBER.fullmatch(left) and NUMBER.fullmatch(right)):
        return False
    absolute, relative = (tolerance, 0.0) if not isinstance(tolerance, dict) else (tolerance.get("absolute", 0.0), tolerance.get("relative", 0.0))
    return abs(float(left) - float(right)) <= absolute + relative * max(abs(float(left)), abs(float(right)))


def discrepancies(rebuilt: pd.DataFrame, file: pd.DataFrame, numbers: dict[str, float | dict]) -> list[str]:
    """Return a line for each way the rows of the file differ from those rebuilt from the supplement.

    The rows are compared in order. A column in ``numbers`` is compared as a number, with that tolerance (see
    :func:`same_number`); any other column as text.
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
