"""Report files: one small file per dataset, and a summary assembled from them.

A stage that works on one dataset at a time writes that dataset's report row
to its own file (``data/reports/<stage>/<dataset>.csv``, or under
``data/reports/<scheme>`` for a stage done once per split scheme), so that
datasets can be processed independently and in parallel. The summary of a
stage (``<stage>_summary.csv`` next to that directory) is put together from
those files and holds nothing more than they do.

Files are written only when their content would change. A file that is redone
with the same content keeps its modification time, and nothing that depends
on it looks out of date.
"""

import io
import os
from pathlib import Path

import pandas as pd


def write_if_changed(path: Path, content: bytes) -> bool:
    """Write a file in one step, and only if its content would change."""
    if path.exists() and path.read_bytes() == content:
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(f"{path.name}.{os.getpid()}.part")
    partial.write_bytes(content)
    partial.replace(path)
    return True


def row_text(row: dict) -> str:
    """Return a report row as the text of its file: a header and one line."""
    return pd.DataFrame([row]).to_csv(index=False, lineterminator="\n")


def write_row(root: Path, directory: Path, row: dict) -> None:
    """Write the report row of one dataset."""
    write_if_changed(root / directory / f"{row['dataset']}.csv", row_text(row).encode())


def read_rows(root: Path, directory: Path) -> dict[str, dict]:
    """Return the recorded report rows of a stage, by dataset."""
    if not (root / directory).exists():
        return {}
    rows = (pd.read_csv(path).to_dict("records")[0] for path in sorted((root / directory).glob("*.csv")))
    return {row["dataset"]: row for row in rows}


def summary_text(root: Path, directory: Path, order: list[str]) -> str:
    """Return the summary of a stage: the rows of the datasets in ``order`` that have one."""
    texts = [path.read_text() for name in order if (path := root / directory / f"{name}.csv").exists()]
    if not texts:
        return ""
    headers = {text.split("\n", 1)[0] for text in texts}
    if len(headers) > 1:
        raise ValueError(f"the files in {directory} have different columns")
    return headers.pop() + "\n" + "".join(text.split("\n", 1)[1] for text in texts)


def write_summary(root: Path, directory: Path, summary: Path, order: list[str]) -> None:
    """Assemble the summary of a stage from its per-dataset files."""
    write_if_changed(root / summary, summary_text(root, directory, order).encode())


def summary_has(root: Path, directory: Path, summary: Path, name: str) -> bool:
    """Whether the summary holds the same row for a dataset as the dataset's own file."""
    row, path = root / directory / f"{name}.csv", root / summary
    if not (row.exists() and path.exists()):
        return False
    recorded = pd.read_csv(io.StringIO(row.read_text())).to_dict("records")[0]
    return recorded in pd.read_csv(path).to_dict("records")


def write_summaries(root: Path) -> None:
    """Assemble the summary reports of the cleanup stage and of the partitions of every scheme."""
    from .config import REPORT_DIR, REPORT_FILE, load_config
    from .split import load_split_parameters, split_report, split_report_dir

    order = list(load_config(root)["datasets"])
    write_summary(root, REPORT_DIR, REPORT_FILE, order)
    for scheme in load_split_parameters(root)["schemes"]:
        write_summary(root, split_report_dir(scheme), split_report(scheme), order)
