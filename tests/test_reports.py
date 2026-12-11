"""Per-dataset report files and the summaries assembled from them."""

import os
from pathlib import Path

from uqbench.reports import read_rows, summary_has, summary_text, write_if_changed, write_row, write_summary

DIRECTORY, SUMMARY = Path("reports/stage"), Path("reports/stage_summary.csv")


def test_an_unchanged_file_keeps_its_time(tmp_path):
    path = tmp_path / "file.csv"
    assert write_if_changed(path, b"a\n")
    os.utime(path, (1, 1))
    assert not write_if_changed(path, b"a\n")
    assert path.stat().st_mtime == 1
    assert write_if_changed(path, b"b\n")
    assert path.stat().st_mtime != 1


def test_summary_is_assembled_in_the_given_order(tmp_path):
    for name, count in (("b", 2), ("a", 1), ("c", 3)):
        write_row(tmp_path, DIRECTORY, {"dataset": name, "molecules": count})
    assert read_rows(tmp_path, DIRECTORY)["b"] == {"dataset": "b", "molecules": 2}
    assert summary_text(tmp_path, DIRECTORY, ["c", "a", "missing"]) == "dataset,molecules\nc,3\na,1\n"


def test_summary_has_detects_a_differing_row(tmp_path):
    write_row(tmp_path, DIRECTORY, {"dataset": "a", "molecules": 1})
    assert not summary_has(tmp_path, DIRECTORY, SUMMARY, "a")  # no summary yet
    write_summary(tmp_path, DIRECTORY, SUMMARY, ["a"])
    assert summary_has(tmp_path, DIRECTORY, SUMMARY, "a")
    write_row(tmp_path, DIRECTORY, {"dataset": "a", "molecules": 2})
    assert not summary_has(tmp_path, DIRECTORY, SUMMARY, "a")
