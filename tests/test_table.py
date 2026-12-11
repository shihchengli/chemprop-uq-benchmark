import pytest

from uqbench.table import update_table

TEXT = r"""Before.
\begin{table}[H]
\begin{tabular}{llccc}
Dataset & Description & Tasks & Points & Ref. \\
\midrule
Big & synthetic data & 1 & 1,000\tnote{\textdaggerdbl} & \citenum{a} \\
Small & something measured & 1 & 20 & \citenum{b} \\
Other & not managed & 1 & 5 & \citenum{c} \\
\bottomrule
\end{tabular}
\label{tab:dataset}
\end{table}
Small & outside the table & 1 & 20 & \citenum{b} \\
"""


def test_cells_are_replaced_and_the_rest_is_kept():
    rows = {
        "Big": {"tasks": "1", "count": "1,234"},
        "Small": {"tasks": "2", "count": "17", "description": "measured in rats", "reference": r"\citenum{d}"},
    }
    text, notes = update_table(TEXT, "tab:dataset", rows)
    assert r"Big & synthetic data & 1 & 1,234\tnote{\textdaggerdbl} & \citenum{a} \\" in text
    assert r"Small & measured in rats & 2 & 17 & \citenum{d} \\" in text
    assert r"Other & not managed & 1 & 5 & \citenum{c} \\" in text
    assert r"Small & outside the table & 1 & 20 & \citenum{b} \\" in text  # only the table is touched
    assert len(text.splitlines()) == len(TEXT.splitlines())
    assert any(note.startswith("Other: left unchanged") for note in notes)

    again, _ = update_table(text, "tab:dataset", rows)
    assert again == text


def test_missing_row_or_label_is_an_error():
    with pytest.raises(ValueError, match="rows not found"):
        update_table(TEXT, "tab:dataset", {"Absent": {"tasks": "1", "count": "1"}})
    with pytest.raises(ValueError, match="expected exactly one"):
        update_table(TEXT, "tab:other", {})
