"""Keep the dataset table of the manuscript in step with the cleaned datasets.

For each row listed in ``config/table.yaml``, the number of tasks is taken from
``config/datasets.yaml`` and the number of data points (rows) from the cleanup report; a row that names a scenario
(``used_by``) counts the molecules that scenario uses (training, validation, calibration and test), which can be
fewer than the cleaned rows.
A description or reference given in ``config/table.yaml`` replaces the cell of
the manuscript. Anything after the number in the data-points cell (a table
note mark, for instance) is kept, and so are all other rows and all other text.
"""

import difflib
import re
from pathlib import Path

import yaml

from .clean import recorded_rows
from .config import load_config
from .scenarios import scenario_data

TABLE_CONFIG = Path("config") / "table.yaml"
CELLS = ("name", "description", "tasks", "count", "reference")

ROW = re.compile(
    r"^(?P<name>[^&\\]+?)\s*&\s*(?P<description>[^&]*?)\s*&\s*(?P<tasks>[^&]*?)\s*&"
    r"\s*(?P<count>[^&]*?)\s*&\s*(?P<reference>.*?)\s*\\\\\s*$"
)


def table_rows(root: Path) -> tuple[str, dict[str, dict]]:
    """Return the table's LaTeX label and, by row name, the cells to set."""
    with open(root / TABLE_CONFIG) as file:
        table = yaml.safe_load(file)
    datasets = load_config(root)["datasets"]
    recorded = recorded_rows(root)
    rows = {}
    for row in table["rows"]:
        name, dataset = row["name"], row["dataset"]
        if dataset not in recorded:
            raise ValueError(f"{name}: dataset '{dataset}' is not in the cleanup report")
        rows[name] = {key: row[key] for key in ("description", "reference") if key in row}
        count = recorded[dataset]["data_points"]
        if "used_by" in row:
            count = int((scenario_data(root, row["used_by"])[0]["role"] != "").sum())
        rows[name] |= {"tasks": str(len(datasets[dataset]["targets"])), "count": f"{count:,}"}
    return table["label"], rows


def update_table(text: str, label: str, rows: dict[str, dict]) -> tuple[str, list[str]]:
    """Return the manuscript text with the table updated, and a note on each row."""
    marker = rf"\label{{{label}}}"
    if text.count(marker) != 1:
        raise ValueError(f"expected exactly one {marker} in the manuscript")
    end = text.index(marker)
    start = text.rindex(r"\begin{table}", 0, end)

    notes, seen, lines = [], set(), []
    for line in text[start:end].split("\n"):
        match = ROW.match(line)
        if not match or match["name"] not in rows:
            if match:
                notes.append(f"{match['name']}: left unchanged (not in {TABLE_CONFIG})")
            lines.append(line)
            continue
        old = match.groupdict()
        new = old | rows[old["name"]]
        # Keep what follows the number, such as a table note mark.
        new["count"] += re.sub(r"^[\d,]+", "", old["count"])
        seen.add(old["name"])
        changed = [f"{key}: {old[key]} -> {new[key]}" for key in CELLS if old[key] != new[key]]
        notes.append(f"{old['name']}: " + ("; ".join(changed) if changed else "no change"))
        lines.append(" & ".join(new[key] for key in CELLS) + r" \\")

    missing = [name for name in rows if name not in seen]
    if missing:
        raise ValueError(f"rows not found in the table: {', '.join(missing)}")
    return text[:start] + "\n".join(lines) + text[end:], notes


def update_manuscript(root: Path, manuscript: Path, write: bool = False) -> bool:
    """Show the changes the table needs and, with ``write``, make them.

    Returns True if the table was already up to date.
    """
    old = manuscript.read_text()
    new, notes = update_table(old, *table_rows(root))
    print("\n".join(notes), end="\n\n")
    if new == old:
        print("The table is up to date.")
        return True
    diff = difflib.unified_diff(old.splitlines(), new.splitlines(), "before", "after", lineterm="", n=0)
    print("\n".join(diff))
    if write:
        manuscript.write_text(new)
        print(f"\nUpdated {manuscript}")
    else:
        print("\nNothing written. Run again with --write to update the manuscript.")
    return False
