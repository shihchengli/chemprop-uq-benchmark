"""Keep the systematic-noise tables of the manuscript in step with the measures of the controlled experiments.

Each table gives, for the molecules with the larger and with the smaller noise of a scenario, the mean standard
deviation that each method predicts (``mean_sigma`` of the ``noise`` grouping of
``results/controlled/metrics_groups.csv``), in the sequence of the manuscript: Ensemble, Dropout, Evidential, MVE, QR,
CMVE, CQR. The tabular environment is written again; the caption, the label and the rest of the manuscript are not
touched. A table whose scenario has no results yet is left as it is.
"""

import difflib
from pathlib import Path

import pandas as pd

from .scenario_metrics import RESULTS

# name in the table, method and calibration in the group measures
COLUMNS = (
    ("Ensemble", "ensemble", "raw"),
    ("Dropout", "dropout", "raw"),
    ("Evidential", "evidential", "raw"),
    ("MVE", "mve", "raw"),
    ("QR", "quantile", "raw"),
    ("CMVE", "mve", "conformal"),
    ("CQR", "quantile", "conformal"),
)
# LaTeX label of the table -> (scenario, the rows: the molecules with the larger noise first, then those with the smaller)
NOISE_TABLES = {
    "tab:systematic_noise_violet": ("noise20_nitrogen", (("Nitrogen-containing", "High Noise"), ("Nitrogen-free", "Low Noise"))),
    "tab:systematic_noise_orange": ("noise20_half", (("Positive-Enthalpy", "High Noise"), ("Negative-Enthalpy", "Low Noise"))),
}
GROUPS = ("True", "False")  # in the noise grouping: the molecule is in the group with the larger noise, or is not


def noise_cells(measures: pd.DataFrame, scenario: str) -> dict[str, list[pd.Series]]:
    """Return, for each group of the noise grouping, the row of the measures of every column of the tables."""
    rows = measures[(measures["scenario"] == scenario) & (measures["grouping"] == "noise")].assign(group=lambda frame: frame["group"].astype(str))
    cells = {}
    for group in GROUPS:
        cells[group] = []
        for name, method, calibration in COLUMNS:
            chosen = rows[(rows["method"] == method) & (rows["calibration"] == calibration) & (rows["group"] == group)]
            if len(chosen) != 1:
                raise ValueError(f"{scenario}: no rows for {name} in group {group} of the noise grouping" if chosen.empty else f"{scenario}: {name} has several rows in group {group}")
            cells[group].append(chosen.iloc[0])
    return cells


def noise_values(measures: pd.DataFrame, scenario: str) -> dict[str, list[str]]:
    """Return, for each group, the mean predicted standard deviation of each column, with two decimals.

    A raw method with test molecules whose standard deviation is infinite (the evidential variance is infinite when its
    parameter alpha is 1) has an unbounded mean, which is written as infinity. Molecules whose standard deviation is
    zero, negative or undefined (an interval that shrank to nothing or crossed) are left out of the mean instead, like
    all molecules without a usable standard deviation of a conformalized method.
    """
    return {group: [unbounded(row) if unbounded(row) else f"{row['mean_sigma']:.2f}" for row in rows] for group, rows in noise_cells(measures, scenario).items()}


def unbounded(row: pd.Series) -> str:
    """Return the infinity symbol for a raw method whose standard deviation is infinite for some molecules, else an empty string."""
    return r"$\infty$" if row["calibration"] == "raw" and row["n_infinite_sigma"] else ""


def tabular(values: dict[str, list[str]], rows: tuple[tuple[str, str], ...]) -> str:
    """Return the tabular environment of a table."""
    count = len(COLUMNS)
    lines = [r"\begin{tabular}{" + "c" * (count + 1) + "}", r"\toprule", " & " + " & ".join(name for name, _, _ in COLUMNS) + r" \\ " + rf"\cline{{2-{count + 1}}}"]
    for (heading, noise), group in zip(rows, GROUPS, strict=True):
        label = r"\begin{tabular}[c]{@{}c@{}}" + rf"{heading} \\ ({noise})" + r"\end{tabular}"
        lines.append(label + " & " + " & ".join(values[group]) + r" \\" + (r" \bottomrule" if group == GROUPS[-1] else ""))
    lines.append(r"\end{tabular}")
    return "\n".join(lines)


def update_noise_tables(text: str, measures: pd.DataFrame) -> tuple[str, list[str]]:
    """Return the manuscript text with the noise tables written again, and a note on each table."""
    notes = []
    for label, (scenario, rows) in NOISE_TABLES.items():
        marker = rf"\label{{{label}}}"
        if text.count(marker) != 1:
            raise ValueError(f"expected exactly one {marker} in the manuscript")
        if scenario not in set(measures["scenario"]):
            notes.append(f"{label}: left unchanged (no results for {scenario} yet)")
            continue
        table = text.rindex(r"\begin{table}", 0, text.index(marker))
        caption = text.index(r"\caption{", table)
        start = text.index(r"\begin{tabular}{", table)  # the outer one: those inside its cells have an optional argument
        end = text.rindex(r"\end{tabular}", start, caption) + len(r"\end{tabular}")
        new = tabular(noise_values(measures, scenario), rows)
        notes.append(f"{label}: " + ("no change" if text[start:end] == new else f"updated from {scenario}"))
        text = text[:start] + new + text[end:]
        for group, cells in noise_cells(measures, scenario).items():
            for (name, _, _), row in zip(COLUMNS, cells, strict=True):
                if row["n_unusable_sigma"]:
                    what = "the mean is unbounded" if unbounded(row) else "they are left out of the mean"
                    notes.append(f"  {label}: {int(row['n_unusable_sigma'])} molecules without a finite positive sigma for {name} (group {group}); {what}")
    return text, notes


def update_manuscript(root: Path, manuscript: Path, write: bool = False) -> bool:
    """Show the changes the noise tables need and, with ``write``, make them.

    Returns True if the tables were already up to date.
    """
    path = root / RESULTS / "metrics_groups.csv"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run `uqbench scenario-metrics` first.")
    old = manuscript.read_text()
    measures = pd.read_csv(path)
    if "n_infinite_sigma" not in measures:
        raise ValueError(f"{path} was written before the count of infinite standard deviations existed. Run `uqbench scenario-metrics` again.")
    new, notes = update_noise_tables(old, measures)
    print("\n".join(notes), end="\n\n")
    if new == old:
        print("The tables are up to date.")
        return True
    diff = difflib.unified_diff(old.splitlines(), new.splitlines(), "before", "after", lineterm="", n=0)
    print("\n".join(diff))
    if write:
        manuscript.write_text(new)
        print(f"\nUpdated {manuscript}")
    else:
        print("\nNothing written. Run again with --write to update the manuscript.")
    return False
